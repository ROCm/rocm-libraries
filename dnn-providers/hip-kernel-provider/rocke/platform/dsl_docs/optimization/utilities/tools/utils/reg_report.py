#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Minimal static register-pressure report for a bare AMDGPU .hsaco object.

Standalone stdlib-only CLI (intentionally independent of the ``rocke`` package).
Reads ELF notes via ``llvm-readelf --notes`` and disassembles via
``llvm-objdump -d -l`` to report allocated resources, a static occupancy ceiling
matched to LLVM's AMDGPU occupancy model (with hardware LDS allocation
granules), peak live VGPR/AGPR counts from backward CFG liveness, and top
defining source lines when debug info is present.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
ELF_MAGIC = b"\x7fELF"
ROCM_DEFAULT_ROOT = Path("/opt/rocm")
# Hardware / upstream LLVM AMDGPU occupancy-model limits per CU/SIMD for CDNA3
# (gfx942) and CDNA4 (gfx950): LDS bytes/CU (64 KiB / 160 KiB) rounded up to
# hardware allocation granules (512 B on gfx942, 1280 B on gfx950, matching
# upstream LLVM's ``LDSAllocationGranularity``), unified VGPR+AGPR file
# (512/SIMD, granule 8), SGPR file (800/SIMD -> 8 waves <=100, 7 waves
# 101..108), 8 waves/SIMD, 4 SIMDs/CU, wave64, max 1024 threads/wg.
# Older AMD LLVM 20 divided LDS unrounded; current LLVM rounds up to
# LDS_GRANULE before computing workgroups/CU.
LDS_PER_CU = {"gfx942": 65536, "gfx950": 163840}
LDS_GRANULE = {"gfx942": 512, "gfx950": 1280}
VGPR_POOL, VGPR_GRANULE, SGPR_POOL = 512, 8, 800
MAX_WAVES, SIMDS_PER_CU, WAVE_SIZE, MAX_WORKGROUP_SIZE = 8, 4, 64, 1024
NREG, VMASK = 1024, (1 << 512) - 1  # bits 0..511 = v*, 512..1023 = a*
ALL_REGS = (1 << NREG) - 1
NOTE_KEYS = (
    "vgpr_count",
    "agpr_count",
    "sgpr_count",
    "vgpr_spill_count",
    "sgpr_spill_count",
    "private_segment_fixed_size",
    "group_segment_fixed_size",
    "max_flat_workgroup_size",
)

_HDR = re.compile(r"^([0-9a-fA-F]+) <([^>]+)>:$")
_INS = re.compile(r"^\t(\S+)\s*(.*?)\s*// ([0-9A-Fa-f]{12}):")
_LBL = re.compile(r"<([^+>]+)(?:\+0x([0-9a-fA-F]+))?>")
_SRC = re.compile(r"^;\s*(.+):(\d+)\s*$")
_REG = re.compile(r"(?<![\w.])([va])(?:(\d+)|\[(\d+):(\d+)\])(?![\w])")
_ARCH = re.compile(r"amdhsa\.target:\s+\S*?(gfx[0-9a-z-]+)")
_KV = re.compile(r"^(?:  - |    )\.(\w+):\s*(.+?)\s*$", re.M)
_PART_OP = re.compile(r"writelane|mac|dot\d*c|mfma|_dpp|_sdwa|swap|permlane")
# Result type = first type token of the mnemonic (v_<op>_<dst>[_<src>]); a
# pk/pkN/NxpkM token before it (or a v_pk_* op) packs that many elements.
_TYPE_TOK = re.compile(r"(?:[fiub]|bf|fp)(\d+)")
_PACK_TOK = re.compile(r"(?:(\d+)x)?pk(\d*)[a-z]*")
_DS_LD = re.compile(r"^ds_(read|bpermute|permute|swizzle|consume|append)")


class ReportError(ValueError):
    """Raised on invalid code objects, unsupported targets, or missing tools."""


class Insn(NamedTuple):
    addr: int
    op: str
    args: str
    target: int | None
    source: str | None


def find_tool(name: str) -> str:
    """Locate a ROCm LLVM binary, checking ROCm installs before generic PATH."""
    env = os.environ.get("ROCM_PATH")
    roots = ([Path(env)] if env else []) + [ROCM_DEFAULT_ROOT]
    subs = ("llvm/bin", "lib/llvm/bin", "core/lib/llvm/bin")
    dirs = [r / s for r in roots for s in subs]
    for cand in [*(d / name for d in dirs), shutil.which(name)]:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise ReportError(f"{name} not found (searched {', '.join(map(str, dirs))}, PATH)")


def _run(argv: list[str]) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr.strip() or str(exc)
        raise ReportError(f"{Path(argv[0]).name} failed: {msg}") from None


def validate_hsaco(path: Path) -> None:
    if not path.is_file():
        raise ReportError(f"{path}: file not found")
    magic = path.read_bytes()[: len(BUNDLE_MAGIC)]
    if magic.startswith(BUNDLE_MAGIC):
        raise ReportError(
            f"NOT_YET_IMPLEMENTED: {path}: clang offload bundle not supported; "
            "pass a bare .hsaco ELF"
        )
    if not magic.startswith(ELF_MAGIC):
        raise ReportError(f"{path}: not an ELF code object")


def parse_notes(text: str, kernel: str | None = None):
    m_arch = _ARCH.search(text)
    if not m_arch:
        raise ReportError("ELF notes contain no amdhsa.target architecture")
    arch = m_arch.group(1)
    if arch not in LDS_PER_CU:
        ok = ", ".join(sorted(LDS_PER_CU))
        raise ReportError(
            f"NOT_YET_IMPLEMENTED: unsupported arch {arch!r} (supported: {ok})"
        )
    m_sec = re.search(r"(?ms)^amdhsa\.kernels:\s*\n(.*?)(?=^amdhsa\.|^\.\.\.|\Z)", text)
    if not m_sec:
        raise ReportError("ELF notes contain no amdhsa.kernels metadata")
    body = m_sec.group(1)
    starts = [m.start() for m in re.finditer(r"(?m)^  - \.", body)]
    kernels: dict[str, dict[str, int]] = {}
    for a, b in zip(starts, starts[1:] + [len(body)]):
        fields = dict(_KV.findall(body[a:b]))
        sym = fields.get("symbol", "")
        name = sym[:-3] if sym.endswith(".kd") else (sym or fields.get("name", ""))
        if not name:
            raise ReportError("kernel entry in ELF notes missing .symbol/.name")
        if name in kernels:
            raise ReportError(f"duplicate kernel {name!r} in ELF notes")
        missing = [k for k in NOTE_KEYS if k not in fields]
        if missing:
            raise ReportError(
                f"kernel {name!r} missing ELF note fields: {', '.join(missing)}"
            )
        try:
            meta = {k: int(fields[k]) for k in NOTE_KEYS}
        except ValueError as exc:
            raise ReportError(
                f"kernel {name!r} has non-integer metadata: {exc}"
            ) from None
        if any(v < 0 for v in meta.values()):
            raise ReportError(f"kernel {name!r} has negative metadata value")
        wg_max = meta["max_flat_workgroup_size"]
        if wg_max <= 0 or wg_max > MAX_WORKGROUP_SIZE:
            raise ReportError(
                f"kernel {name!r} has invalid max_flat_workgroup_size {wg_max} "
                f"(expected 1..{MAX_WORKGROUP_SIZE})"
            )
        kernels[name] = meta
    if not kernels:
        raise ReportError("no kernel entries found in ELF notes")
    if kernel is not None:
        if kernel not in kernels:
            avail = ", ".join(sorted(kernels))
            raise ReportError(f"kernel {kernel!r} not found (available: {avail})")
        return arch, kernel, kernels[kernel]
    if len(kernels) > 1:
        avail = ", ".join(sorted(kernels))
        raise ReportError(f"{len(kernels)} kernels in object ({avail}); pass --kernel")
    name = next(iter(kernels))
    return arch, name, kernels[name]


def operands(args: str) -> list[str]:
    out, cur, depth = [], [], 0
    for ch in args:
        depth += (ch in "[(") - (ch in "])")
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if tail := "".join(cur).strip():
        out.append(tail)
    return out


def reg_mask(text: str) -> int:
    mask = 0
    for rfile, one, lo_s, hi_s in _REG.findall(text):
        off = 0 if rfile == "v" else 512
        lo, hi = (int(one), int(one)) if one else (int(lo_s), int(hi_s))
        if lo > hi or hi >= 512:
            raise ReportError(f"invalid register range {rfile}[{lo}:{hi}]")
        mask |= ((1 << (hi - lo + 1)) - 1) << (off + lo)
    return mask


def parse_disassembly(text: str, kernel: str) -> list[Insn]:
    funcs: dict[str, list[Insn]] = {}
    cur_name, cur_base, cur_src = None, 0, None
    for line in text.splitlines():
        if m := _HDR.match(line):
            cur_base, cur_name, cur_src = int(m.group(1), 16), m.group(2), None
            funcs[cur_name] = []
        elif cur_name is not None and (m := _SRC.match(line)):
            ln = int(m.group(2))
            cur_src = f"{Path(m.group(1).strip()).name}:{ln}" if ln > 0 else None
        elif cur_name is not None and (m := _INS.match(line)):
            lbl = _LBL.search(line)
            off = int(lbl.group(2), 16) if lbl and lbl.group(2) else 0
            tgt = cur_base + off if lbl and lbl.group(1) == cur_name else None
            funcs[cur_name].append(
                Insn(int(m.group(3), 16), m.group(1), m.group(2), tgt, cur_src)
            )
    if kernel not in funcs or not funcs[kernel]:
        raise ReportError(f"kernel {kernel!r} not found or empty in disassembly")
    return funcs[kernel]


def narrow_dst(op: str) -> bool:
    """True when a VALU result type fills under 32 bits (e.g. f16, packed fp8)."""
    toks = op.split("_")
    for i, tok in enumerate(toks[1:], 1):
        if m := _TYPE_TOK.fullmatch(tok):
            pk = _PACK_TOK.fullmatch(toks[i - 1]) or _PACK_TOK.fullmatch(toks[1])
            count = int(pk[1] or 1) * int(pk[2] or 2) if pk else 1
            return count * int(m[1]) < 32
    return False


def use_def(op: str, args: str) -> tuple[int, int, bool, bool]:
    """Return (uses_mask, defs_mask, partial_write, unknown_regs)."""
    if op.startswith("s_"):
        unk = op.startswith("s_set_gpr_idx")
        return (ALL_REGS if unk else 0), 0, False, unk
    ops, allr = operands(args), reg_mask(args)
    if op.startswith("v_"):
        if not ops:
            return allr, 0, False, False
        dst = reg_mask(ops[0])
        if op.startswith("v_mfma") and len(ops) >= 4 and reg_mask(ops[3]) != dst:
            return reg_mask(", ".join(ops[1:])), dst, False, False
        part = bool(_PART_OP.search(op)) or narrow_dst(op)
        if "swap" in op or "permlane" in op:
            dst = reg_mask(" ".join(ops[:2]))
        return reg_mask(", ".join(ops[1:])) | (dst if part else 0), dst, part, False
    fam = op.split("_", 1)[0]
    if fam in ("ds", "global", "buffer", "tbuffer", "flat", "scratch", "image"):
        dma = "lds" in op or re.search(r"(^|\s)lds(\s|$)", args) is not None
        atom = "atomic" in op
        rtn = (fam == "ds" and "_rtn" in op) or (
            atom and fam != "ds" and bool(re.search(r"\b(sc0|glc)\b", args))
        )
        ld = (fam == "ds" and bool(_DS_LD.match(op))) or (fam != "ds" and "load" in op)
        if dma or not ops or not (ld or rtn):
            return allr, 0, False, False
        dst = reg_mask(ops[0])
        part = "d16" in op or rtn
        return reg_mask(", ".join(ops[1:])) | (dst if part else 0), dst, part, False
    return ALL_REGS, 0, True, True


def _fixpoint(n: int, init: int, neighbors: list[list[int]], step) -> list[int]:
    st, work, queued = [init] * n, list(range(n - 1, -1, -1)), [True] * n
    while work:
        i = work.pop()
        queued[i] = False
        new = step(i, st)
        if new != st[i]:
            st[i] = new
            for nb in neighbors[i]:
                if not queued[nb]:
                    queued[nb] = True
                    work.append(nb)
    return st


def analyse_liveness(insns: list[Insn], top: int = 5) -> dict[str, object]:
    """Run backward CFG liveness and attribute peak live registers to source lines.

    Flagged conservative blind spots (trigger a warning line in output):
    indirect jumps/calls (``s_setpc``/``s_swappc``), relative GPR indexing
    (``s_set_gpr_idx*``), and unrecognized op families. Unflagged conservative
    model assumptions: partial writes are treated as read-modify-write, and
    kernel entry assumes packed work-item IDs in ``v0``.
    """
    n = len(insns)
    pos = {ins.addr: i for i, ins in enumerate(insns)}
    succ: list[list[int]] = [[] for _ in range(n)]
    unknown = [False] * n
    ud = [use_def(ins.op, ins.args) for ins in insns]
    for i, ins in enumerate(insns):
        nxt = [i + 1] if i + 1 < n else []
        if ins.op.startswith("s_endpgm"):
            continue
        if ins.op == "s_branch" or ins.op.startswith("s_cbranch"):
            if ins.target in pos:
                succ[i].append(pos[ins.target])
            else:
                unknown[i] = True
            if ins.op != "s_branch":
                succ[i].extend(nxt)
        elif ins.op.startswith("s_swappc"):
            unknown[i] = True
            succ[i].extend(nxt)
        elif ins.op.startswith(("s_setpc", "s_cbranch_g_fork", "s_cbranch_join")):
            unknown[i] = True
        else:
            succ[i].extend(nxt)
    pred: list[list[int]] = [[] for _ in range(n)]
    for i, targets in enumerate(succ):
        for s in targets:
            pred[s].append(i)

    def live_out(i: int, st: list[int]) -> int:
        out = ALL_REGS if unknown[i] else 0
        for s in succ[i]:
            out |= st[s]
        return out

    def live_step(i: int, st: list[int]) -> int:
        u, d, part, unk = ud[i]
        out = live_out(i, st)
        return ALL_REGS if unk else (u | (out if part else out & ~d))

    def may_step(i: int, st: list[int]) -> int:
        val = 1  # v0 holds packed work-item IDs on gfx942/gfx950
        for p in pred[i]:
            val |= st[p] | ud[p][1]
        return val

    live_in = _fixpoint(n, 0, pred, live_step)
    may = _fixpoint(n, 1, succ, may_step)
    occ = []
    for i in range(n):
        d = ud[i][1]
        lin, lout = live_in[i] & may[i], (live_out(i, live_in) & (may[i] | d)) | d
        occ.append(lin if lin.bit_count() >= lout.bit_count() else lout)

    totals = [m.bit_count() for m in occ]
    p_idx = totals.index(max(totals))
    p_mask = occ[p_idx]
    has_dbg = any(ins.source is not None for ins in insns)
    by_src: dict[str, int] = {}
    if has_dbg:
        for r in range(NREG):
            if not (p_mask >> r & 1):
                continue
            bit, defs, seen = 1 << r, set(), set()
            hit = bool(ud[p_idx][1] & bit)
            if hit:
                defs.add(p_idx)
            stack = list(pred[p_idx]) if not hit or ud[p_idx][2] else []
            while stack:
                j = stack.pop()
                if j in seen:
                    continue
                seen.add(j)
                if ud[j][1] & bit:
                    defs.add(j)
                    if not ud[j][2]:
                        continue
                stack.extend(pred[j])
            key = (insns[min(defs)].source or "unknown") if defs else "kernel entry"
            by_src[key] = by_src.get(key, 0) + 1
    return {
        "peak_total": totals[p_idx],
        "peak_vgpr": (p_mask & VMASK).bit_count(),
        "peak_agpr": (p_mask >> 512).bit_count(),
        "peak_addr": insns[p_idx].addr,
        "peak_source": insns[p_idx].source,
        "top_sources": sorted(by_src.items(), key=lambda kv: (-kv[1], kv[0]))[:top],
        "has_debug": has_dbg,
        "unknown_targets": sum(unknown),
        "unknown_ops": sum(1 for _, _, _, unk in ud if unk),
        "occupied_counts": totals,
    }


def _vgpr_waves(count: int) -> int:
    return min(
        MAX_WAVES, VGPR_POOL // (math.ceil(max(count, 1) / VGPR_GRANULE) * VGPR_GRANULE)
    )


def compute_occupancy(arch: str, meta: dict[str, int], workgroup_size: int):
    """Compute gfx942/gfx950 workgroups-per-CU occupancy ceiling and binding resource."""
    if arch not in LDS_PER_CU:
        raise ReportError(f"NOT_YET_IMPLEMENTED: unsupported arch {arch!r}")
    if "max_flat_workgroup_size" not in meta:
        raise ReportError("metadata missing max_flat_workgroup_size")
    max_wg = meta["max_flat_workgroup_size"]
    if max_wg <= 0 or max_wg > MAX_WORKGROUP_SIZE:
        raise ReportError(
            f"invalid max_flat_workgroup_size {max_wg} (expected 1..{MAX_WORKGROUP_SIZE})"
        )
    if workgroup_size <= 0 or workgroup_size > max_wg:
        raise ReportError(
            f"workgroup_size must be in 1..{max_wg}, got {workgroup_size}"
        )
    v_w = _vgpr_waves(meta["vgpr_count"])
    s_w = min(MAX_WAVES, SGPR_POOL // max(meta["sgpr_count"], 1))
    waves_wg = math.ceil(workgroup_size / WAVE_SIZE)
    wgs_cap = MAX_WAVES * SIMDS_PER_CU // waves_wg
    wg_w = min(MAX_WAVES, math.ceil(wgs_cap * waves_wg / SIMDS_PER_CU))
    lds = meta["group_segment_fixed_size"]
    if lds == 0:
        lds_wgs, l_w = None, MAX_WAVES
    else:
        gran = LDS_GRANULE[arch]
        lds_alloc = ((lds + gran - 1) // gran) * gran
        lds_wgs = LDS_PER_CU[arch] // lds_alloc
        l_w = min(MAX_WAVES, math.ceil(lds_wgs * waves_wg / SIMDS_PER_CU))
    limits = {"vgpr": v_w, "sgpr": s_w, "lds": l_w, "workgroup": wg_w}
    waves = min(limits.values())
    wgs_waves = waves * SIMDS_PER_CU // waves_wg
    wgs = wgs_waves if lds_wgs is None else min(wgs_waves, lds_wgs)
    bound = (
        [] if waves == MAX_WAVES else sorted(k for k, v in limits.items() if v == waves)
    )
    return {
        "waves_per_simd": waves,
        "waves_per_workgroup": waves_wg,
        "workgroups_per_cu": wgs,
        "bound_by": bound,
        "limits": limits,
        "workgroup_size": workgroup_size,
    }


def format_report(
    arch, kernel, meta, occ, live, *, wg_source: str = "from .max_flat_workgroup_size"
) -> str:
    bound = "/".join(occ["bound_by"]) if occ["bound_by"] else "none (hardware max)"
    psrc = f" ({live['peak_source']})" if live["peak_source"] else ""
    lines = [
        f"kernel: {kernel}  arch: {arch}",
        f"allocated: VGPR {meta['vgpr_count']} (includes AGPR {meta['agpr_count']})  "
        f"SGPR {meta['sgpr_count']}  "
        f"spills v{meta['vgpr_spill_count']}/s{meta['sgpr_spill_count']}  "
        f"scratch {meta['private_segment_fixed_size']} B  "
        f"LDS {meta['group_segment_fixed_size']} B  "
        f"wg_size {occ['workgroup_size']} ({wg_source})",
        f"occupancy ceiling (static): {occ['workgroups_per_cu']} wg/CU "
        f"({occ['waves_per_simd']} waves/SIMD, {occ['waves_per_workgroup']} waves/wg)  "
        f"bound by: {bound}",
        f"peak live (static estimate): {live['peak_total']} ({live['peak_vgpr']} VGPR, "
        f"{live['peak_agpr']} AGPR) at {hex(live['peak_addr'])}{psrc}",
    ]
    if live["has_debug"] and live["top_sources"]:
        lines.append("top source lines at peak:")
        lines.extend(f"  {cnt:>3} regs  {src}" for src, cnt in live["top_sources"])
    if live["unknown_targets"] or live["unknown_ops"]:
        lines.append(
            f"warning: {live['unknown_targets']} unresolvable control transfer(s), "
            f"{live['unknown_ops']} unmodeled/indexed op(s); liveness is conservative there"
        )
    return "\n".join(lines)


def report_hsaco(hsaco: Path, *, kernel=None, workgroup_size=None, top: int = 5) -> str:
    if top < 1:
        raise ReportError(f"--top must be >= 1, got {top}")
    validate_hsaco(hsaco)
    notes = _run([find_tool("llvm-readelf"), "--notes", str(hsaco)])
    arch, selected, meta = parse_notes(notes, kernel)
    wg = meta["max_flat_workgroup_size"] if workgroup_size is None else workgroup_size
    wg_src = (
        "override" if workgroup_size is not None else "from .max_flat_workgroup_size"
    )
    occ = compute_occupancy(arch, meta, wg)
    disasm = _run([find_tool("llvm-objdump"), "-d", "-l", f"--mcpu={arch}", str(hsaco)])
    live = analyse_liveness(parse_disassembly(disasm, selected), top=top)
    return format_report(arch, selected, meta, occ, live, wg_source=wg_src)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="reg_report.py",
        description="Static register-pressure and occupancy report for one .hsaco.",
    )
    ap.add_argument("hsaco", type=Path, help="bare AMDGPU .hsaco code object")
    ap.add_argument("--kernel", help="kernel symbol (required if >1 kernel in object)")
    ap.add_argument("--workgroup-size", type=int, help="threads/workgroup override")
    ap.add_argument("--top", type=int, default=5, help="top source lines (default: 5)")
    args = ap.parse_args(argv)
    try:
        out = report_hsaco(
            args.hsaco,
            kernel=args.kernel,
            workgroup_size=args.workgroup_size,
            top=args.top,
        )
        print(out)
    except ReportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
