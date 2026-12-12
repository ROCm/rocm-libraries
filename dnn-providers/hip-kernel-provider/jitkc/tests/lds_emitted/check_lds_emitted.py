#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The LDS accesses std.lds prices against the LDS instructions jitkc emits, CPU only (no GPU, no emulator).

  python3 tests/lds_emitted/check_lds_emitted.py <build-dir>                       # the gate (ctest, nogpu)
  python3 tests/lds_emitted/check_lds_emitted.py <build-dir> --report DESC --target gfx942 [--knob k=v]...
                                                                                     # any kernel: every ds_* op

How. Each kernel is compiled (`jitkc compile --emit isa`: the disassembly of the shipped code object). A small
evaluator runs the kernel's integer address arithmetic (VALU / SALU / 64-bit adds, the subset LDS addressing
uses) over every lane of every wave of one workgroup, in program order, loop bodies once (the first iteration;
branches are not followed, exec masks are ignored). Values it cannot know (kernel arguments, workgroup ids,
loaded data, any instruction outside the subset) are unknown; an LDS address that depends on one is reported
"unresolved", never guessed. Each resolved ds_* instruction gives per-lane byte addresses (two sets for
read2 / write2), which kb/tools/jitkc_lds.py prices with the target's model (std/target.lua, LDS block).

The gate compiles tests/lds_emitted/lds_emitted.jitkc (std.lds layouts "auto" and "pad8", two tile shapes) for
every target with both an LDS model row and a matrix atom. Its note "lds_emitted" lists every access std.lds
priced (class, cycles, per-lane addresses at buffer 0). Checks, per access:
  (a) form: an emitted ds instruction (or one half of a read2 / write2) has exactly those per-lane addresses and
      the class the model priced. A pair of priced b64 accesses fused into ds_read2_b64 / ds_write2_b64 (a form
      the model has no class for) is reported as KNOWN_GAP, not a failure; any other difference fails;
  (b) price: the model's cycles for the emitted addresses equal the priced cycles (same-class matches);
and every emitted ds_* instruction of the kernel is matched by a priced access (no LDS access the model missed).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "kb", "tools"))
import jitkc_lds as LDS  # noqa: E402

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
]
M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1

# ------------------------------------------------------------------------------------------- ISA text


def kernel_lines(asm):
    """[(text, label or None)] of the kernel body: from the first function label to s_endpgm's block end."""
    out = []
    inside = False
    for raw in asm.splitlines():
        line = raw.split(";", 1)[0].rstrip()
        s = line.strip()
        if not s:
            continue
        if not inside:
            if s.endswith(":") and not s.startswith("."):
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
    for tok in [t.strip() for t in rest.split(",")] if rest else []:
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


def parse(asm):
    """[(index, mnemonic, ops, mods)] and loops [(first index, last index)] (a backward branch to a label)."""
    insts, labels, branches = [], {}, []
    for text, label in kernel_lines(asm):
        if label is not None:
            labels[label] = len(insts)
            continue
        for part in text.split("::"):  # VOPD: two instructions on one line
            part = part.strip()
            mn, _, rest = part.partition(" ")
            ops, mods = split_ops(rest.strip())
            insts.append((len(insts), mn, ops, mods))
            if mn.startswith("s_cbranch") or mn == "s_branch":
                branches.append((len(insts) - 1, ops[0] if ops else ""))
    loops = [(labels[t], i) for i, t in branches if t in labels and labels[t] <= i]
    return insts, loops


# ------------------------------------------------------------------------------------------- evaluator

REG = re.compile(r"^([vs])(?:(\d+)|\[(\d+):(\d+)\])$")


def regs_of(op):
    """('v' | 's', [indices]) or None."""
    m = REG.match(op)
    if not m:
        return None
    if m.group(2) is not None:
        return m.group(1), [int(m.group(2))]
    return m.group(1), list(range(int(m.group(3)), int(m.group(4)) + 1))


def literal(op):
    try:
        return int(op, 0) & M32
    except ValueError:
        return None


class Wave:
    """Per-lane integer values of one wave: v[r] a list (None = unknown), s[r] an int or None."""

    def __init__(self, wave, tid0):
        self.n = wave
        self.v = {0: [(tid0 + lane) & M32 for lane in range(wave)]}
        self.s = {}

    def get(self, op, lane_vec=True):
        """32-bit operand as a per-lane list (or None for unknown)."""
        if (
            op.startswith("-")
            or op.startswith("|")
            or op.startswith("neg(")
            or op.startswith("abs(")
        ):
            return None
        r = regs_of(op)
        if r:
            kind, idx = r
            if kind == "v":
                return self.v.get(idx[0])
            x = self.s.get(idx[0])
            return None if x is None else [x] * self.n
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
                return [x | (y << 32) for x, y in zip(a, b)]
            a, b = self.s.get(lo), self.s.get(hi)
            return None if a is None or b is None else [a | (b << 32)] * self.n
        x = self.get(op)
        return x  # a 32-bit literal or register, zero-extended

    def put(self, op, vals, width=32):
        r = regs_of(op)
        if not r:
            return
        kind, idx = r
        for k, reg in enumerate(idx):
            if vals is None:
                w = None
            elif width == 64:
                w = [(x >> (32 * k)) & M32 for x in vals] if k < 2 else None
            else:
                w = [x & M32 for x in vals] if k == 0 else None
            if kind == "v":
                self.v[reg] = w
            else:
                self.s[reg] = None if w is None else w[0]


def s32(x):
    return x - (1 << 32) if x & 0x80000000 else x


def i24(x):
    x &= 0xFFFFFF
    return x - (1 << 24) if x & 0x800000 else x


def lanewise(fn, *cols):
    if any(c is None for c in cols):
        return None
    return [fn(*xs) & M32 for xs in zip(*cols)]


BIN = {
    "add_u32": lambda a, b: a + b,
    "add_nc_u32": lambda a, b: a + b,
    "add_i32": lambda a, b: a + b,
    "add_co_u32": lambda a, b: a + b,
    "sub_u32": lambda a, b: a - b,
    "sub_nc_u32": lambda a, b: a - b,
    "sub_i32": lambda a, b: a - b,
    "sub_co_u32": lambda a, b: a - b,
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
    "mul_lo_u32": lambda a, b: a * b,
    "mul_i32": lambda a, b: a * b,
    "mul_u32_u24": lambda a, b: (a & 0xFFFFFF) * (b & 0xFFFFFF),
    "mul_i32_i24": lambda a, b: i24(a) * i24(b),
    "max_u32": max,
    "min_u32": min,
    "max_i32": lambda a, b: max(s32(a), s32(b)),
    "min_i32": lambda a, b: min(s32(a), s32(b)),
    "lshl1_add_u32": lambda a, b: (a << 1) + b,
    "lshl2_add_u32": lambda a, b: (a << 2) + b,
    "lshl3_add_u32": lambda a, b: (a << 3) + b,
    "lshl4_add_u32": lambda a, b: (a << 4) + b,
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
    "mad_u32_u16": lambda a, b, c: (a & 0xFFFF) * (b & 0xFFFF) + c,
    "bfe_u32": lambda a, b, c: (a >> (b & 31)) & ((1 << (c & 31)) - 1),
    "bfi_b32": lambda a, b, c: (a & b) | (~a & c),
}


def base_mnemonic(mn):
    for suf in ("_e32", "_e64", "_e64_dpp", "_dpp", "_sdwa"):
        if mn.endswith(suf):
            return mn[: -len(suf)], suf in ("_dpp", "_sdwa", "_e64_dpp")
    return mn, False


def step(w, mn, ops, mods):
    """Executes one non-LDS instruction on wave w (unknown results for anything outside the subset)."""
    if not ops:
        return
    base, special = base_mnemonic(mn)
    if mn.startswith("v_dual_"):
        base = "v_" + mn[len("v_dual_") :]
    dst = ops[0]
    if base.startswith(
        ("s_load", "s_buffer_load", "global_", "buffer_", "flat_", "scratch_", "image_")
    ) or base.startswith("ds_"):
        if base.startswith(
            (
                "s_load",
                "s_buffer_load",
                "global_load",
                "buffer_load",
                "flat_load",
                "scratch_load",
            )
        ):
            w.put(dst, None)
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
        )
    ) and not base.startswith("v_cmpx"):
        return
    if special or "op_sel" in mods:
        w.put(dst, None)
        return
    op = base[2:] if base.startswith(("v_", "s_")) else base
    srcs = ops[1:]
    # carry-out forms (v_add_co_u32 vD, vcc | s[..] | null, a, b; v_mad_u64_u32 v[D:D+1], s[..] | null, a, b, c):
    # drop the carry destination
    if (
        op in ("add_co_u32", "sub_co_u32", "subrev_co_u32", "mad_u64_u32")
        and len(srcs) >= 3
        and (srcs[0] in ("vcc", "vcc_lo", "null") or srcs[0].startswith("s"))
    ):
        srcs = srcs[1:]
    if op in ("mov_b32", "movk_i32", "mov_b64"):
        if op == "mov_b64":
            w.put(dst, w.get64(srcs[0]), 64)
        else:
            w.put(dst, w.get(srcs[0]))
        return
    if op == "readfirstlane_b32":
        x = w.get(srcs[0])
        w.put(dst, None if x is None else [x[0]] * w.n)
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
                ((max(0, lane - 32) if hi else min(lane, 32)) + b[lane]) & M32
                for lane in range(w.n)
            ],
        )
        return
    if op == "lshl_add_u64":
        a, b, c = w.get64(srcs[0]), w.get(srcs[1]), w.get64(srcs[2])
        w.put(
            dst,
            (
                None
                if None in (a, b, c)
                else [((x << (y & 63)) + z) & M64 for x, y, z in zip(a, b, c)]
            ),
            64,
        )
        return
    if op == "mad_u64_u32" and len(srcs) == 3:
        a, b, c = w.get(srcs[0]), w.get(srcs[1]), w.get64(srcs[2])
        w.put(
            dst,
            (
                None
                if None in (a, b, c)
                else [(x * y + z) & M64 for x, y, z in zip(a, b, c)]
            ),
            64,
        )
        return
    if op in ("add_u64", "add_nc_u64", "add_co_u64"):
        a, b = w.get64(srcs[0]), w.get64(srcs[1])
        w.put(
            dst, None if None in (a, b) else [(x + y) & M64 for x, y in zip(a, b)], 64
        )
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
    if op in BIN and len(srcs) >= 2:
        w.put(dst, lanewise(BIN[op], w.get(srcs[0]), w.get(srcs[1])))
        return
    if op in TER and len(srcs) >= 3:
        w.put(dst, lanewise(TER[op], w.get(srcs[0]), w.get(srcs[1]), w.get(srcs[2])))
        return
    w.put(dst, None)


# ------------------------------------------------------------------------------------------- LDS ops

DS = re.compile(
    r"^ds_(read|write|load|store)(2st64|2|_2addr_stride64|_2addr)?_(b32|b64|b96|b128|u8|i8|u16|i16|b8|b16)"
    r"(_d16_hi|_d16|_tr_b16|_tr_b8|_tr_b4|_tr16_b64)?$"
)


def ds_form(mn):
    """(op 'read'|'write', pair kind None|'2'|'2st64', width bits or name, tr suffix) of an LDS memory op, or None."""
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


def ds_addresses(w, mn, ops, mods):
    """[(class, [addr per lane or None])] of one ds_* op: one entry, or two for read2 / write2 (one per offset)."""
    f = ds_form(mn)
    if f is None:
        return None
    op, pk, width, tr = f
    a = ops[1] if op == "read" else ops[0]
    base = w.get(a)
    if base is None:
        return [("unresolved", None)]
    if pk is None:
        off = int(mods.get("offset", "0"), 0)
        if tr:
            cls = "read_tr16_b64" if tr in ("_tr_b16",) else "read_tr" + tr
        elif width in ("b32", "b64", "b96", "b128"):
            cls = "%s_%s" % (op, width)
        else:
            cls = "%s_%s" % (op, width)  # sub-dword: no model class
        return [(cls, [(x + off) & 0xFFFFFFFF for x in base])]
    size = 4 if width == "b32" else 8
    scale = size * (64 if pk == "2st64" else 1)
    o0, o1 = int(mods.get("offset0", "0"), 0), int(mods.get("offset1", "0"), 0)
    if width == "b32" and pk == "2" and o1 == o0 + 1:
        # adjacent dwords: the model's read2_b32 / write2_b32 (its two passes are the two offsets)
        return [("%s2_b32" % op, [(x + o0 * 4) & M32 for x in base])]
    # any other pair: two halves, each priced as its single-address class (the model has no class for the pair)
    tag = "%s2%s_%s" % (op, "st64" if pk == "2st64" else "", width)
    return [
        (tag + "#0", [(x + o0 * scale) & M32 for x in base]),
        (tag + "#1", [(x + o1 * scale) & M32 for x in base]),
    ]


def evaluate(asm, wave, workgroup):
    """[{index, mnemonic, in_loop, parts: [(class, addrs)]}] per wave (a list per wave)."""
    insts, loops = parse(asm)
    in_loop = lambda i: any(a <= i <= b for a, b in loops)  # noqa: E731
    waves = []
    for wv in range(max(1, workgroup // wave)):
        w = Wave(wave, wv * wave)
        found = []
        for i, mn, ops, mods in insts:
            if mn.startswith("ds_"):
                parts = ds_addresses(w, mn, ops, mods)
                if parts is not None:
                    found.append(
                        {
                            "index": i,
                            "mnemonic": mn,
                            "in_loop": in_loop(i),
                            "parts": parts,
                        }
                    )
                    if ds_form(mn)[0] == "read":
                        w.put(ops[0], None)
                elif (
                    mn.startswith("ds_bpermute")
                    or mn.startswith("ds_permute")
                    or mn.startswith("ds_swizzle")
                ):
                    w.put(ops[0], None)
                else:
                    found.append(
                        {
                            "index": i,
                            "mnemonic": mn,
                            "in_loop": in_loop(i),
                            "parts": [("unmodelled", None)],
                        }
                    )
                    if ops:
                        w.put(ops[0], None)
                continue
            step(w, mn, ops, mods)
        waves.append(found)
    return waves


# ------------------------------------------------------------------------------------------- pricing


def price(models, arch, cls, addrs):
    """(cycles, conflict-free floor of the class, class priced) under the target's model, or None when it has no
    such class. One half of a non-adjacent read2 / write2 (class "read2_b64#0" ...) is priced as its single-address
    class: an approximation, the model has no pair class beyond adjacent b32."""
    c = cls
    if "#" in c:
        c = re.sub(r"2(st64)?_", "_", c.split("#")[0], count=1)
    row = models.get(arch.split(":")[0], {}).get(c)
    if row is None or addrs is None:
        return None
    cyc = LDS.cost(row, c, addrs)[0]
    floor = LDS.cost(row, c, LDS.contig(len(addrs), c))[0]
    return cyc, floor, c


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
        ecls = hit["cls"].split("#")[0]
        mn = hit["f"]["mnemonic"]
        if ecls == acc["cls"]:
            p = price(models, target, ecls, hit["addrs"])
            cyc = p[0] if p else None
            if (
                acc.get("cycles") is not None
                and cyc is not None
                and cyc != acc["cycles"]
            ):
                errors.append(
                    "%s: %s %s: priced %s cycles, emitted %s prices %s"
                    % (tag, acc["tag"], ecls, acc["cycles"], mn, cyc)
                )
            log.append(
                "%-34s %-16s %-14s priced %3s  emitted %3s  %s"
                % (tag, acc["tag"], ecls, acc["cycles"], cyc, mn)
            )
        elif (
            "#" in hit["cls"] and re.sub(r"2(st64)?_", "_", ecls, count=1) == acc["cls"]
        ):
            p = price(models, target, hit["cls"], hit["addrs"])
            gaps.append(
                "%s: %s priced %s (%s cycles); emitted as one half of %s (inst %d), a form the model has no class for"
                " (each half priced as %s: %s)"
                % (
                    tag,
                    acc["tag"],
                    acc["cls"],
                    acc["cycles"],
                    mn,
                    hit["f"]["index"],
                    acc["cls"],
                    p[0] if p else "?",
                )
            )
        else:
            errors.append(
                "%s: %s priced %s, emitted %s (inst %d)"
                % (tag, acc["tag"], acc["cls"], mn, hit["f"]["index"])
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
                e, g = check_one(models, jitkc, t, k, td, log)
                errors += e
                gaps += g
    for line in log:
        print("  " + line)
    for g in gaps:
        print("KNOWN_GAP " + g)
    for e in errors:
        print("FAIL " + e)
    print(
        "check_lds_emitted: %d priced accesses matched, %d known gaps, %d failures"
        % (len(log), len(gaps), len(errors))
    )
    return 1 if errors else 0


# ------------------------------------------------------------------------------------------- report


MMA = re.compile(r"^v_(?:mfma|wmma|smfmac)\w*?_(\d+)x(\d+)x(\d+)")


def analyze(jitkc, desc, target, knobs):
    """Every ds_* instruction of a kernel priced under the target's model (worst wave of one workgroup), plus what a
    whole-dispatch estimate needs: {target, waves, wave, rows: [{index, mnemonic, cls, loop, cycles, floor, state}],
    loop_mma, other_mma, mma_mnk}. None (and the diagnostic) when the compile fails."""
    models = LDS.load_models()
    with tempfile.TemporaryDirectory(prefix="jitkc-lds-report-") as td:
        res, meta, asm = compile_(jitkc, desc, target, knobs, td)
        if meta is None:
            return None, res.get("diagnostic", "")
        wave = int(meta["amdhsa"][".wavefront_size"])
        waves = evaluate(asm, wave, wg_size(meta))
        insts, loops = parse(asm)
    rows = {}
    for found in waves:
        for f in found:
            for k, (cls, addrs) in enumerate(f["parts"]):
                p = price(models, target, cls, addrs) if addrs else None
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
                    },
                )
                if addrs is None:
                    r["state"] = cls
                elif p is None:
                    r["state"] = "no model class"
                elif r["state"] == "ok":
                    r["cycles"] = max(r["cycles"] or 0, p[0])
                    r["floor"] = p[1]
    in_loop = lambda i: any(a <= i <= b for a, b in loops)  # noqa: E731
    lm = om = 0
    mnk = None
    for i, mn, _, _ in insts:
        m = MMA.match(mn)
        if m:
            mnk = [int(x) for x in m.groups()]
            if in_loop(i):
                lm += 1
            else:
                om += 1
    return {
        "target": target,
        "knobs": knobs,
        "waves": len(waves),
        "wave": wave,
        "rows": [rows[k] for k in sorted(rows)],
        "loop_mma": lm,
        "other_mma": om,
        "mma_mnk": mnk,
    }, None


def report(jitkc, desc, target, knobs, loop_only, as_json):
    r, diag = analyze(jitkc, desc, target, knobs)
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
        print(head + " cycles %3d floor %3d%s" % (x["cycles"], x["floor"], flag))
    print("  total %d cycles, floor %d" % (tot, flo))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("--report")
    ap.add_argument("--target", default="gfx942")
    ap.add_argument("--knob", action="append", default=[])
    ap.add_argument("--loop-only", action="store_true")
    ap.add_argument(
        "--json", action="store_true", help="--report: the analysis as JSON"
    )
    a = ap.parse_args()
    jitkc = os.path.join(a.build, "jitkc")
    if not os.path.exists(jitkc) and os.path.exists(jitkc + ".exe"):
        jitkc += ".exe"
    if a.report:
        knobs = dict(kv.split("=", 1) for kv in a.knob)
        return report(jitkc, a.report, a.target, knobs, a.loop_only, a.json)
    return gate(jitkc)


if __name__ == "__main__":
    sys.exit(main())
