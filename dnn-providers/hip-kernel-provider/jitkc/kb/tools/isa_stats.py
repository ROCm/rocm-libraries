#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Instruction statistics for an AMDGPU disassembly (.s), e.g. from `jitkc compile --emit isa`.

Counts, per kernel and per innermost loop body:
  matrix ops (wmma/mfma/swmmac/smfmac), global/buffer/flat loads and stores by width (keys
  `global.load.b128`, `buffer.load.b128`, `flat.store.b32`, ...; one key per address space),
  LDS loads and stores by width, s_waitcnt (by counter), barriers, cache invalidates,
  s_delay_alu, VOPD dual-issue pairs, scalar loads, VALU/SALU totals,
  MFMA / SMFMAC operands by register file (`matrix.dst.agpr` / `.vgpr`, `matrix.srcc.agpr` / `.vgpr` / `.const`,
  `matrix.srcab.agpr` / `.vgpr`: A and B counted separately) and AGPR moves (`accvgpr_read`, `accvgpr_write`,
  `accvgpr_mov`; also counted in `valu`), lane reads and writes (`readlane`, `writelane`: v_readlane_b32 /
  v_writelane_b32, where SGPR lane spills show; also counted in `valu`),
and the resource lines the compiler prints (VGPR, SGPR, spills, scratch, LDS, occupancy).
parse(path, text=True) also keeps each kernel's and loop's instructions as "mnemonic operands" strings (`text`),
for the ISA rules of tools/golden.py.

Usage:
  isa_stats.py kernel.s                 # JSON on stdout
  isa_stats.py kernel.s --text          # compact table
  isa_stats.py --diff base.s cand.s     # per-counter delta (cand - base), JSON (or --text)

Artifact-level only: works on any gfx9/gfx11/gfx12 disassembly, whatever produced it.
"""
import argparse
import json
import re
import sys
from collections import Counter, OrderedDict

MATRIX = re.compile(r"^v_(s?wmma|s?mfma|smfmac|swmmac)\w*")
VMEM = re.compile(r"^(global|buffer|flat|scratch)_(load|store|atomic)_(\w+)")
LDS = re.compile(
    r"^ds_(load|read|store|write|bpermute|permute|swizzle|add|max|min|cmpst)\w*"
)
INVAL = re.compile(
    r"^(buffer_gl[01]_inv|buffer_wbinvl1\w*|buffer_inv|buffer_wbl2\w*|global_inv|global_wb)"
)
BRANCH = re.compile(r"^s_(cbranch_\w+|branch)\s+(\.\w+)")
RESOURCE_LINES = {
    "vgpr": re.compile(r"^\s*;\s*NumVgprs:\s*(\d+)"),
    "agpr": re.compile(r"^\s*;\s*NumAgprs:\s*(\d+)"),
    "sgpr": re.compile(r"^\s*;\s*NumSgprs:\s*(\d+)"),
    "scratch_bytes": re.compile(r"^\s*;\s*ScratchSize:\s*(\d+)"),
    "occupancy_waves_per_simd": re.compile(r"^\s*;\s*Occupancy:\s*(\d+)"),
    "lds_bytes": re.compile(r"^\s*;\s*LDSByteSize:\s*(\d+)"),
    "vgpr_spill": re.compile(r"^\s*\.vgpr_spill_count:\s*(\d+)"),
    "sgpr_spill": re.compile(r"^\s*\.sgpr_spill_count:\s*(\d+)"),
    "next_free_vgpr": re.compile(r"^\s*\.amdhsa_next_free_vgpr\s+(\d+)"),
    "wavefront_size32": re.compile(r"^\s*\.amdhsa_wavefront_size32\s+(\d+)"),
    "wgp_mode": re.compile(r"^\s*\.amdhsa_workgroup_processor_mode\s+(\d+)"),
}


def width_of(suffix):
    """Width tag of a memory op suffix: b32/b64/b128/dwordx4/d16_hi_b16/u8 ... -> 'b128' etc."""
    m = re.search(r"(?:^|_)(b|u|i)(8|16|32|64|96|128)$", suffix)
    if m:
        return "b" + m.group(2)
    m = re.search(r"dwordx(\d)", suffix)
    if m:
        return "b%d" % (32 * int(m.group(1)))
    if suffix.endswith("dword"):
        return "b32"
    if "ubyte" in suffix or "sbyte" in suffix or suffix.endswith("byte"):
        return "b8"
    if "ushort" in suffix or "sshort" in suffix or "short" in suffix:
        return "b16"
    return suffix


def reg_file(op):
    """'agpr' / 'vgpr' / 'const' of one operand: a[0:15], acc5 -> agpr; v[0:1], v3 -> vgpr; anything else
    (an inline constant, an SGPR) -> const."""
    if re.match(r"^(a\[|a\d|acc)", op):
        return "agpr"
    if re.match(r"^v(\[|\d)", op):
        return "vgpr"
    return "const"


def operands(ops):
    """Top-level operands of an operand text, modifiers (cbsz:1, blgp:2, ...) dropped."""
    return [
        o.strip() for o in ops.split(",") if o.strip() and ":" not in o.split("[")[0]
    ]


def classify(mn, ops, c):
    """Adds one instruction (mnemonic + operand text) to counter c."""
    c["instructions"] += 1
    if MATRIX.match(mn):
        c["matrix"] += 1
        c["matrix." + mn] += 1
        if (
            "mfma" in mn
        ):  # v_mfma_* / v_smfmac_*: dst, srcA, srcB, srcC (smfmac: index last)
            o = operands(re.sub(r"\s+\w+:\S+", "", ops))
            if len(o) >= 3:
                c["matrix.dst." + reg_file(o[0])] += 1
                for ab in o[1:3]:
                    c["matrix.srcab." + reg_file(ab)] += 1
            if len(o) >= 4:
                c["matrix.srcc." + reg_file(o[3])] += 1
        return
    m = VMEM.match(mn)
    if m:
        space, kind, rest = m.groups()
        if space == "buffer" and rest.startswith(("gl", "wb", "inv")):
            pass
        else:
            # Keep the address space: a global_load -> buffer_load change is a compiler-gate check
            # (`--diff` must show global.load.* falling and buffer.load.* rising); flat stays flat.
            c["%s.%s.%s" % (space, kind, width_of(rest))] += 1
            if space == "scratch":
                c["scratch_ops"] += 1
            return
    if INVAL.match(mn):
        c["cache_invalidate"] += 1
        return
    m = LDS.match(mn)
    if m:
        kind = m.group(1)
        kind = {"read": "load", "write": "store"}.get(kind, kind)
        if kind in ("load", "store"):
            c["lds.%s.%s" % (kind, width_of(mn.split("_", 2)[-1]))] += 1
        else:
            c["lds." + kind] += 1
        return
    if mn == "s_waitcnt":
        c["s_waitcnt"] += 1
        for cnt in ("vmcnt", "lgkmcnt", "expcnt", "vscnt"):
            if cnt + "(" in ops:
                c["s_waitcnt." + cnt] += 1
                if cnt + "(0)" in ops:
                    c["s_waitcnt.%s(0)" % cnt] += 1
        return
    if mn.startswith("s_waitcnt_"):
        c["s_waitcnt"] += 1
        c[mn] += 1
        return
    if mn in ("s_barrier", "s_barrier_signal", "s_barrier_wait"):
        c["barrier"] += 1
        return
    if mn == "s_delay_alu":
        c["s_delay_alu"] += 1
        return
    if mn.startswith("v_dual_"):
        c["vopd_pairs"] += 1
        c["valu"] += 2
        return
    if mn.startswith(("s_load", "s_buffer_load")):
        c["scalar_load"] += 1
        return
    if mn.startswith(("s_cbranch", "s_branch")):
        c["branch"] += 1
        return
    if mn.startswith("v_accvgpr_"):
        c[
            {
                "v_accvgpr_read_b32": "accvgpr_read",
                "v_accvgpr_write_b32": "accvgpr_write",
            }.get(mn, "accvgpr_mov")
        ] += 1
    if mn in ("v_readlane_b32", "v_writelane_b32"):
        # SGPR lane spills read back and written (and any lane access a kernel does on purpose)
        c[mn[2:-4]] += 1
    if mn.startswith("v_"):
        c["valu"] += 1
        if "cvt" in mn:
            c["valu.cvt"] += 1
        return
    if mn.startswith("s_"):
        c["salu"] += 1


# ---- MFMA dependency hazards (the waits inline assembly must keep: LLVM's hazard pass does not see into it) ----------
# Wait states between two instructions: one per instruction in between, N + 1 for s_nop N (straight-line text order;
# a loop body is also scanned twice in a row, for the back edge). Rules (CDNA2 ISA sec. 7.2 Tables 26-27, CDNA3 ISA
# sec. 7.5 Table 37, CDNA4 ISA sec. 7.6 Table 38; kb/gpu/cdna-common.md):
#   hazard.valu_to_mfma  a VALU instruction writes a VGPR / AGPR that an MFMA reads as SrcA, SrcB or SrcC with fewer
#                        than 2 wait states between them
#   hazard.mfma_to_valu  a non-MFMA instruction (VALU, LDS, memory) reads a register an MFMA wrote, or an MFMA reads
#                        it as SrcA / SrcB, with fewer waits than the MFMA's pipeline needs: by its cycles (8, 16, 32,
#                        64) 5, 7, 11, 19 on gfx90a / gfx942 and 5, 8, 12, 20 on gfx950 (an MFMA reading it as SrcC
#                        accumulates through the forwarding path and is not counted)
# Loads writing an MFMA operand need s_waitcnt only and are not counted. Both are 0 for code LLVM scheduled alone.
MFMA_WAITS = {"gfx950": {8: 5, 16: 8, 32: 12, 64: 20}}
MFMA_WAITS_DEFAULT = {8: 5, 16: 7, 32: 11, 64: 19}
REG = re.compile(r"\b([va])(?:\[(\d+):(\d+)\]|(\d+)\b)")


def regs_of(op):
    """{("v", n) | ("a", n)} of one operand text."""
    out = set()
    for m in REG.finditer(op):
        lo = int(m.group(2) if m.group(2) is not None else m.group(4))
        hi = int(m.group(3)) if m.group(3) is not None else lo
        out |= {(m.group(1), r) for r in range(lo, hi + 1)}
    return out


def mfma_cycles(mn, target):
    m = re.search(r"_(\d+)x(\d+)x(\d+)", mn)
    if not m:
        return 64
    dim = int(m.group(1))
    if dim == 4:
        return 8
    f32 = (
        re.search(r"(?<!x)f32$", mn) is not None
        and "xf32" not in mn
        and not mn.endswith("_f32_f16")
    )
    old = target in ("gfx908", "gfx90a")
    c = 32 if dim == 32 else 16
    return 2 * c if (f32 or old) else c


def hazards(insts, target):
    """(valu_to_mfma, mfma_to_valu) violations in a straight-line list of (mnemonic, operands)."""
    waits_for = MFMA_WAITS.get(target, MFMA_WAITS_DEFAULT)
    last_valu = {}  # reg -> position (wait-state clock) of its last VALU write
    last_mfma = {}  # reg -> (position, required waits) of its last MFMA write
    clock = 0
    v2m = m2v = 0
    for mn, ops in insts:
        o = operands(re.sub(r"\s+\w+:\S+", "", ops))
        if MATRIX.match(mn) and "mfma" in mn:
            dst = regs_of(o[0]) if o else set()
            srcs = [regs_of(x) for x in o[1:4]]
            if any(clock - last_valu[r] < 2 for g in srcs for r in g if r in last_valu):
                v2m += 1
            for g in srcs[:2]:
                if any(
                    r in last_mfma and clock - last_mfma[r][0] < last_mfma[r][1]
                    for r in g
                ):
                    m2v += 1
                    break
            req = waits_for.get(mfma_cycles(mn, target), 19) + 1
            for r in dst:
                last_mfma[r] = (clock + 1, req - 1)
                last_valu.pop(r, None)
            clock += 1
            continue
        if mn == "s_nop":
            clock += int(o[0], 0) + 1 if o else 1
            continue
        writes_first = (
            mn.startswith("v_")
            or ("load" in mn)
            or ("read" in mn and mn.startswith("ds_"))
        )
        srcs = o[1:] if writes_first else o
        if any(
            r in last_mfma and clock - last_mfma[r][0] < last_mfma[r][1]
            for x in srcs
            for r in regs_of(x)
        ):
            m2v += 1
        if mn.startswith("v_") and o:
            for r in regs_of(o[0]):
                last_valu[r] = clock + 1
                last_mfma.pop(r, None)
        elif writes_first and o:
            for r in regs_of(o[0]):
                last_valu.pop(r, None)
                last_mfma.pop(r, None)
        clock += 1
    return v2m, m2v


def parse(path, text=False):
    """Returns {kernel: {"resources": {...}, "totals": {...}, "inner_loops": [{"label", "counts"}]}}; with text, also
    "text" (the instructions as "mnemonic operands") on each kernel and loop."""
    kernels = OrderedDict()
    cur = None
    body = []  # (kind, value): ("label", name) or ("inst", mnemonic, operands)
    with open(path, errors="replace") as f:
        lines = f.readlines()
    target = ""
    for line in lines:
        mt = re.search(r"amdgcn-amd-amdhsa--(gfx[0-9a-z-]+?)(?::|\"|$)", line)
        if mt:
            target = mt.group(1)
            break
    meta_kernel = None  # inside the .amdgpu_metadata YAML: the kernel whose keys follow
    for line in lines:
        s = line.strip()
        if s.startswith(".amdgpu_metadata"):
            cur, meta_kernel = None, ""
            continue
        if s.startswith(".end_amdgpu_metadata"):
            meta_kernel = None
            continue
        if meta_kernel is not None:
            mm = re.match(r"^-?\s*\.name:\s*(\S+)", s)
            if mm:
                meta_kernel = mm.group(1)
            for key in ("vgpr_spill", "sgpr_spill"):
                mm = RESOURCE_LINES[key].match(line.replace("- ", "  ", 1))
                if mm and meta_kernel in kernels:
                    kernels[meta_kernel]["resources"][key] = int(mm.group(1))
            continue
        m = re.match(r"^([A-Za-z_][\w.$]*):", line)
        if m and not line.startswith((".", " ", "\t")):
            name = m.group(1)
            cur = kernels.setdefault(name, {"resources": {}, "body": []})
            body = cur["body"]
            continue
        if cur is None:
            continue
        for key, rx in RESOURCE_LINES.items():
            mm = rx.match(line)
            if mm:
                cur["resources"][key] = int(mm.group(1))
        if s.endswith("-- End function") or s.startswith(".Lfunc_end"):
            continue
        m = re.match(r"^(\.L\w+):", s)
        if m:
            body.append(("label", m.group(1)))
            continue
        # llc marks loop headers ("; =>This Inner Loop Header: Depth=1") right after the label.
        if s.startswith(";") and "Loop Header" in s and body and body[-1][0] == "label":
            cur.setdefault("headers", set()).add(body[-1][1])
            continue
        if not s or s.startswith((";", ".", "//")):
            continue
        code = s.split(";", 1)[0].strip()
        if not code:
            continue
        parts = code.split(None, 1)
        body.append(("inst", parts[0], parts[1] if len(parts) > 1 else ""))
    # Resource lines are printed after the function body; attach them to the kernel that owns them.
    for line in lines:
        m = re.match(r"^\s*\.set\s+([\w.$]+)\.num_vgpr,\s*(\d+)", line)
        if m and m.group(1) in kernels:
            kernels[m.group(1)]["resources"].setdefault("vgpr", int(m.group(2)))
    out = OrderedDict()
    for name, k in kernels.items():
        insts = [b for b in k["body"] if b[0] == "inst"]
        if not insts:
            continue
        totals = Counter()
        for _, mn, ops in insts:
            classify(mn, ops, totals)
        v2m, m2v = hazards([(mn, ops) for _, mn, ops in insts], target)
        if v2m or m2v or any(MATRIX.match(mn) for _, mn, _ in insts):
            totals["hazard.valu_to_mfma"] += v2m
            totals["hazard.mfma_to_valu"] += m2v
        # Loops: a branch back to an earlier label. Report the innermost ones (no loop nested inside).
        # When llc annotated loop headers, only those count: an out-of-line if-body placed after its join
        # block also branches backwards and is not a loop.
        # llc's verbose asm names blocks ("; %for.body"); in that form a missing header means "no loop".
        verbose = any("; %" in l for l in lines)
        headers = k.get("headers", set()) if verbose else None
        pos = {}
        loops = []
        for i, b in enumerate(k["body"]):
            if b[0] == "label":
                pos[b[1]] = i
            elif b[0] == "inst":
                bm = BRANCH.match(b[1] + " " + b[2])
                if (
                    bm
                    and bm.group(2) in pos
                    and pos[bm.group(2)] < i
                    and (headers is None or bm.group(2) in headers)
                ):
                    loops.append((pos[bm.group(2)], i, bm.group(2)))
        inner = [
            l
            for l in loops
            if not any(
                o is not l and l[0] <= o[0] and o[1] <= l[1] and o != l for o in loops
            )
        ]
        loop_stats = []
        for lo, hi, label in inner:
            c = Counter()
            for b in k["body"][lo : hi + 1]:
                if b[0] == "inst":
                    classify(b[1], b[2], c)
            body2 = [(b[1], b[2]) for b in k["body"][lo : hi + 1] if b[0] == "inst"]
            if any(MATRIX.match(mn) for mn, _ in body2):
                v2m, m2v = hazards(body2 + body2, target)  # twice: the back edge
                c["hazard.valu_to_mfma"] += v2m
                c["hazard.mfma_to_valu"] += m2v
            loop_stats.append({"label": label, "counts": dict(sorted(c.items()))})
            if text:
                loop_stats[-1]["text"] = [
                    (b[1] + " " + b[2]).strip()
                    for b in k["body"][lo : hi + 1]
                    if b[0] == "inst"
                ]
        out[name] = {
            "resources": k["resources"],
            "totals": dict(sorted(totals.items())),
            "inner_loops": loop_stats,
        }
        if text:
            out[name]["text"] = [(mn + " " + ops).strip() for _, mn, ops in insts]
    return out


def text_table(stats):
    rows = []
    for name, k in stats.items():
        rows.append("== %s" % name)
        r = k["resources"]
        rows.append(
            "   resources: " + ", ".join("%s=%s" % (a, r[a]) for a in sorted(r))
        )
        rows.append(
            "   totals:    "
            + ", ".join("%s=%d" % (a, v) for a, v in k["totals"].items())
        )
        for l in k["inner_loops"]:
            rows.append(
                "   loop %s: " % l["label"]
                + ", ".join("%s=%d" % (a, v) for a, v in l["counts"].items())
            )
    return "\n".join(rows)


def diff(a, b):
    out = OrderedDict()
    for name in OrderedDict.fromkeys(list(a) + list(b)):
        ka, kb = a.get(name, {}), b.get(name, {})
        d = {}
        for sec in ("resources", "totals"):
            sa, sb = ka.get(sec, {}), kb.get(sec, {})
            for key in sorted(set(sa) | set(sb)):
                va, vb = sa.get(key, 0), sb.get(key, 0)
                if va != vb:
                    d["%s.%s" % (sec, key)] = {"base": va, "cand": vb, "delta": vb - va}
        la, lb = ka.get("inner_loops", []), kb.get("inner_loops", [])
        for i in range(max(len(la), len(lb))):
            ca = la[i]["counts"] if i < len(la) else {}
            cb = lb[i]["counts"] if i < len(lb) else {}
            for key in sorted(set(ca) | set(cb)):
                va, vb = ca.get(key, 0), cb.get(key, 0)
                if va != vb:
                    d["loop%d.%s" % (i, key)] = {
                        "base": va,
                        "cand": vb,
                        "delta": vb - va,
                    }
        out[name] = d
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="+")
    ap.add_argument("--diff", action="store_true", help="compare two files: base cand")
    ap.add_argument("--text", action="store_true", help="human-readable output")
    a = ap.parse_args()
    if a.diff:
        if len(a.files) != 2:
            ap.error("--diff needs exactly two files")
        d = diff(parse(a.files[0]), parse(a.files[1]))
        if a.text:
            for name, delta in d.items():
                print("== %s" % name)
                for key, v in delta.items():
                    print(
                        "   %-40s %6d -> %6d  (%+d)"
                        % (key, v["base"], v["cand"], v["delta"])
                    )
        else:
            print(
                json.dumps(
                    {
                        "schema": "jitkc.isa_diff/v0",
                        "base": a.files[0],
                        "cand": a.files[1],
                        "kernels": d,
                    },
                    indent=2,
                )
            )
        return 0
    if len(a.files) != 1:
        ap.error("give one .s file (or --diff base.s cand.s)")
    s = parse(a.files[0])
    if not s:
        print("no kernel bodies found in %s" % a.files[0], file=sys.stderr)
        return 1
    print(
        text_table(s)
        if a.text
        else json.dumps(
            {"schema": "jitkc.isa_stats/v0", "file": a.files[0], "kernels": s}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
