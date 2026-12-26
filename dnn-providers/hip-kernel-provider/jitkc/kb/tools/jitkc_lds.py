#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""jitkc-lds: LDS bank-conflict model for one LDS instruction's per-lane byte addresses (no GPU).

  jitkc_lds.py --arch gfx950 --cls read_b128 --lane-addr "lane * 16"        # one access pattern
  jitkc_lds.py --arch gfx90a --op write --width b64 --lane-addr "lane * 8"   # the same, by op and width
  jitkc_lds.py --models                                                       # every target's model and label
  jitkc_lds.py --self-test                                                    # the gate (ctest jitkc_lds)
  jitkc_lds.py --gen-patterns DIR                                             # probe inputs, one file per target
  jitkc_lds.py --probe-bundle DIR --jitkc BUILD/jitkc [--targets gfx942,...] [--classes read2_b64,...]
                                                                              # probe code objects + patterns
  jitkc_lds.py --ingest RESULTS.jsonl [--write]   # probe results -> jitkc_lds_data.json (adds a target's classes)
  jitkc_lds.py --fit gfx942                                                   # best model for a target's data
  jitkc_lds.py --pad-sweep --arch gfx90a --width b64 --tile-free 128 --pad0-depth 8 --dtype f16

THE MODEL (one source of truth: the LDS block of std/target.lua, which std.lds also reads)
  Per processor and access class (read_b32/b64/b96/b128, write_b32/b64/b96/b128, read2_b32 / write2_b32 =
  ds_read2_b32 / ds_write2_b32 with adjacent offsets, read2_b64 / write2_b64 = ds_read2_b64 / ds_write2_b64 with
  adjacent offsets (RDNA: ds_load_2addr_b64 / ds_store_2addr_b64), read2st64_b64 / write2st64_b64 =
  ds_read2st64_b64 / ds_write2st64_b64 with offsets 0 and 1 (512 bytes apart), read2st64_b32 / write2st64_b32 = the
  b32 forms (256 bytes apart), read_tr16_b64 / read_tr8_b64 / read_tr4_b64 / read_tr6_b96 = gfx950's
  ds_read_b64_tr_b16 / _tr_b8 / _tr_b4 / ds_read_b96_tr_b6, read_b8 / read_b16 / write_b8 / write_b16 = sub-dword
  accesses, one dword a lane: lanes on different bytes of one dword share it).
  A pair class (read2 / write2 / read2st64) prices each offset as one pass; a pair with any other offsets is priced
  pass by pass with the same rule (cost_pair), which is what std.lds does for the pairs the compiler forms:
  - phase: lane masks. Two lanes are served in the same phase when parity(lane & m) agrees for every mask m
    ({} = the whole wave in one phase);
  - period: bytes. In one phase, two different dwords conflict when (dword * 4) % period is equal (a bank of
    period / 4 dword banks); the same dword read by several lanes is one access (broadcast);
  - passes (default 1): the lane's dwords are served in this many passes (read2/write2: offset0, offset1);
  - floor (default 0): the fewest cycles one instruction takes (CDNA writes: their measured throughput limit);
  - cost (cycles) = sum over passes and phases of the largest number of distinct dwords on one bank, at least floor;
  - pending (true): an assumed entry listed for the probe, not measured yet (always UNVERIFIED; std.lds forms no pair
    or split access from it).
  The phase and period form is rocKE's (platform/python/rocke/analysis/lds/profiles); the cost is the
  served-group depth of rocKE helpers/tiling/lds_conflict.py's read port. Each row carries its evidence label:
  VERIFIED(probe ...) = measured here (kb/tools/jitkc_lds_data.json, gated by --self-test), SOURCED(...) = from
  a named source, UNVERIFIED(...) = assumed (a family-mate's rules, named). The tool prices VERIFIED and
  SOURCED rows; an UNVERIFIED row is refused unless --allow-unverified (std.lds uses every row: a layout choice
  changes speed, never results).

THE GATE (--self-test; every pricing call runs it first)
  1. every target's row is well formed and matches its wave size;
  2. rocKE's golden cases (pairs of lanes: conflict / normal / broadcast) for gfx90a, gfx942, gfx950, gfx1201;
  3. gfx1151 probe (kb/gpu/gfx1151.md "LDS banks"): conflict degree per lane stride, times linear in cost;
  4. gfx90a rocprof corpus (rocKE lds_conflict.py): the read port (sum of served-group depths), the write-port
     counter rule and the pad-sweep stripe rule (--pad-sweep only); std.lds.cost's golden table is current
     (tests/std/selftest/lds_model.jitkc checks std.lds against it on every target at compile time);
  5. every row labelled VERIFIED(probe) has recorded probe data, and its predicted cost explains every recorded
     time: time = a + b * cost (a >= 0) with every pattern within FIT_TOL and r^2 >= FIT_R2.

Derived from rocKE platform/python/rocke/analysis/lds/ (profiles gfx90a / gfx942 / gfx950 / gfx1201 and their
golden tests) and platform/python/rocke/helpers/tiling/lds_conflict.py (the gfx90a rocprof corpus, the write-port
and pad-sweep rules), origin/develop. Every result carries its verdict: SIMULATED, never a measurement.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

KB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.dirname(KB)
sys.path.insert(0, os.path.join(B, "tools"))
TARGET_LUA = os.path.join(B, "std", "target.lua")
DATA = os.path.join(KB, "tools", "jitkc_lds_data.json")

# class -> (op, bytes per lane, address alignment the probe and the model assume, dwords per lane)
CLASSES = {
    "read_b32": ("read", 4, 4, 1),
    "read_b64": ("read", 8, 8, 2),
    "read_b96": ("read", 12, 16, 3),
    "read_b128": ("read", 16, 16, 4),
    "read2_b32": ("read", 8, 4, 2),
    "read2_b64": ("read", 16, 8, 4),
    "read2st64_b64": ("read", 8, 8, 4),
    "read_tr16_b64": ("read", 8, 8, 2),
    "read_tr8_b64": ("read", 8, 8, 2),
    "read_tr4_b64": ("read", 8, 8, 2),
    "read_tr6_b96": ("read", 12, 16, 3),
    "write_b32": ("write", 4, 4, 1),
    "write_b64": ("write", 8, 8, 2),
    "write_b96": ("write", 12, 16, 3),
    "write_b128": ("write", 16, 16, 4),
    "write2_b32": ("write", 8, 4, 2),
    "write2_b64": ("write", 16, 8, 4),
    # st64 pairs (offsets 0 and 1 in units of 64 elements) and sub-dword accesses (one dword a lane)
    "read2st64_b32": ("read", 4, 4, 2),
    "write2st64_b32": ("write", 4, 4, 2),
    "write2st64_b64": ("write", 8, 8, 4),
    "read_b8": ("read", 1, 1, 1),
    "read_b16": ("read", 2, 2, 1),
    "write_b8": ("write", 1, 1, 1),
    "write_b16": ("write", 2, 2, 1),
}
# pair classes whose second offset is not adjacent: the second half's dword distance (ds_read2st64: 64 x 8 bytes)
PAIR_GAP_DWORDS = {
    "read2st64_b64": 128,
    "write2st64_b64": 128,
    "read2st64_b32": 64,
    "write2st64_b32": 64,
}
# classes std.lds.cost cannot express (contiguous dwords only): left out of tests/std/selftest/lds_model.jitkc
STD_SKIP = ("read2st64_b64", "write2st64_b64", "read2st64_b32", "write2st64_b32")
WIDTH = {"b32": 4, "b64": 8, "b96": 12, "b128": 16}
PROBE_LDS_BYTES = (
    16384  # the probe's LDS array (kb/gpu/probes/lds_banks/lds_probe.jitkc)
)
PATTERN_VERSION = 1  # patterns are append-only within a version: a new pattern goes at the end of patterns()
FIT_TOL = 0.15  # |measured - fitted| / measured, every pattern
FIT_R2 = 0.98
DRIFT_TOL = 0.05  # the contiguous pattern timed again at the end of its class


RANK = {"UNVERIFIED": 0, "SOURCED": 1, "VERIFIED": 2}


class ModelError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------- std/target.lua
def _lua_tokens(text):
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif text.startswith("--", i):
            while i < n and text[i] != "\n":
                i += 1
        elif c == '"':
            j = text.index('"', i + 1)
            yield ("str", text[i + 1 : j])
            i = j + 1
        elif c.isdigit() or (c == "-" and text[i + 1].isdigit()):
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "x"):
                j += 1
            yield ("num", int(text[i:j], 0))
            i = j
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            w = text[i:j]
            yield ("bool", w == "true") if w in ("true", "false") else ("name", w)
            i = j
        elif c in "{}=,[]":
            yield (c, c)
            i += 1
        else:
            raise ModelError("std/target.lua LDS block: unexpected %r" % c)


def _lua_value(toks, k):
    t, v = toks[k]
    if t in ("str", "num", "bool"):
        return v, k + 1
    if t != "{":
        raise ModelError("std/target.lua LDS block: unexpected token %r" % (v,))
    k += 1
    d, lst = {}, []
    while toks[k][0] != "}":
        if toks[k][0] == "name" and toks[k + 1][0] == "=":
            key = toks[k][1]
            val, k = _lua_value(toks, k + 2)
            d[key] = val
        elif toks[k][0] == "[":
            key = toks[k + 1][1]
            val, k = _lua_value(toks, k + 4)
            d[key] = val
        else:
            val, k = _lua_value(toks, k)
            lst.append(val)
        if toks[k][0] == ",":
            k += 1
    if d and lst:
        raise ModelError("std/target.lua LDS block: a table mixes keys and list items")
    return (lst if lst or not d else d), k + 1


def load_models(path=TARGET_LUA):
    """The LDS block of std/target.lua: {target: {"wave", "label", classes...}}, rows with `like` resolved."""
    text = open(path, encoding="utf-8").read()
    a = text.index("-- BEGIN LDS MODELS")
    b = text.index("-- END LDS MODELS")
    block = text[a:b]
    block = block[block.index("{") :]
    toks = list(_lua_tokens(block))
    raw, _ = _lua_value(toks, 0)
    models = {}

    def resolve(name, seen=()):
        if name in models:
            return models[name]
        if name in seen or name not in raw:
            raise ModelError("LDS model row %s: unknown or cyclic `like`" % name)
        row = dict(raw[name])
        if "like" in row:
            base = resolve(row.pop("like"), seen + (name,))
            merged = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
            label = row.get("label")
            if label:
                # the row's label replaces a class label it does not outrank: never an upgrade
                for c in CLASSES:
                    if (
                        c in merged
                        and RANK[label.split("(")[0]]
                        <= RANK[merged[c]["label"].split("(")[0]]
                    ):
                        merged[c]["label"] = label
            merged.update(row)
            row = merged
        for c in CLASSES:
            if c in row:
                row[c].setdefault("label", row.get("label", "UNVERIFIED"))
                row[c].setdefault("passes", 1)
        models[name] = row
        return row

    for name in raw:
        resolve(name)
    return models


# ------------------------------------------------------------------------------------------- the model
def parity(x):
    return bin(x).count("1") & 1


def phase_of(lane, masks):
    return tuple(parity(lane & m) for m in masks)


def lane_dwords(cls, addr):
    w = CLASSES[cls][3]
    gap = PAIR_GAP_DWORDS.get(cls)
    if gap:
        return [addr // 4 + i for i in range(w // 2)] + [
            addr // 4 + gap + i for i in range(w // 2)
        ]
    return [addr // 4 + i for i in range(w)]


def footprint(cls):
    """Bytes from a lane's address to the end of its last dword."""
    return max(lane_dwords(cls, 0)) * 4 + 4


def cost_pair(row, half_bytes, addrs0, addrs1):
    """Cycles of one read2 / write2 instruction with arbitrary offsets: each offset's per-lane addresses (half_bytes
    a lane: 8 for a *_b64 pair, 4 for *_b32) priced as one pass of the pair class's rule, summed, at least the
    class's floor. Equals cost() for the adjacent offsets the pair classes are measured with.
    """
    one = dict(row, passes=1, floor=0)
    half = "read_b64" if half_bytes == 8 else "read_b32"
    t = cost(one, half, addrs0)[0] + cost(one, half, addrs1)[0]
    return max(t, row.get("floor", 0))


def cost(row, cls, addrs):
    """Cycles of one instruction: addrs[lane] is a byte address or None (inactive lane)."""
    masks, period, passes = row["phase"], row["period"], row["passes"]
    nbank = period // 4
    total = 0
    depth = 1
    for p in range(passes):
        groups = defaultdict(lambda: defaultdict(set))
        for lane, a in enumerate(addrs):
            if a is None:
                continue
            dws = lane_dwords(cls, a)
            per = len(dws) // passes
            for d in dws[p * per : (p + 1) * per]:
                groups[phase_of(lane, masks)][d % nbank].add(d)
        for g in groups.values():
            m = max(len(s) for s in g.values())
            total += m
            depth = max(depth, m)
    return max(total, row.get("floor", 0)), depth


def row_for(models, arch, cls, allow_unverified=False):
    m = models.get(arch)
    if m is None:
        raise ModelError(
            "no LDS model for %s (models: %s)" % (arch, ", ".join(sorted(models)))
        )
    if cls not in m:
        raise ModelError(
            "%s has no LDS model for %s (the instruction is absent or unmodelled)"
            % (arch, cls)
        )
    row = m[cls]
    if row["label"].startswith("UNVERIFIED") and not allow_unverified:
        raise ModelError(
            "%s %s is %s; no number is given (--allow-unverified prices it, labelled)"
            % (arch, cls, row["label"])
        )
    return row


def analyze(models, arch, cls, addrs, allow_unverified=False):
    row = row_for(models, arch, cls, allow_unverified)
    wave = models[arch]["wave"]
    if len(addrs) != wave:
        raise ModelError("%d lane addresses for a wave of %d" % (len(addrs), wave))
    al = CLASSES[cls][2]
    for a in addrs:
        if a is not None and a % al:
            raise ModelError("%s address %d is not %d-byte aligned" % (cls, a, al))
    c, depth = cost(row, cls, addrs)
    base, _ = cost(row, cls, contig(wave, cls))
    return {
        "arch": arch,
        "cls": cls,
        "cycles": c,
        "conflict_free_cycles": base,
        "conflict_cycles": c - base,
        "max_depth": depth,
        "model": {
            "phase": row["phase"],
            "period": row["period"],
            "passes": row["passes"],
            "floor": row.get("floor", 0),
        },
        "label": row["label"],
        "verdict": "SIMULATED (model row %s; not a measurement)" % row["label"],
    }


def classify(row, cls, pairs):
    """rocKE's semantic classes for a few active lanes: 'conflict' | 'broadcast' | 'normal'."""
    masks, nbank = row["phase"], row["period"] // 4
    groups = defaultdict(lambda: defaultdict(set))
    shared = defaultdict(set)
    for lane, a in pairs:
        for d in lane_dwords(cls, a)[: len(lane_dwords(cls, a)) // row["passes"]]:
            groups[phase_of(lane, masks)][d % nbank].add(d)
            shared[(phase_of(lane, masks), d)].add(lane)
    if any(len(s) > 1 for g in groups.values() for s in g.values()):
        return "conflict"
    if any(len(s) > 1 for s in shared.values()):
        return "broadcast"
    return "normal"


# ------------------------------------------------------------------------------------------- probe patterns
def slot_addr(cls, i):
    """Byte address of logical slot i: the lane-contiguous layout of the class. read2_b32 slots are one dword apart
    (a lane's second dword is the next lane's first: one pass touches 32 consecutive dwords); write2_b32 slots are
    8 bytes apart, every second group of 16 shifted by one dword and every group of 32 by two (no two lanes on
    one dword, and each pass's 32 dwords on 32 banks)."""
    if cls == "read2_b32":
        return 4 * i
    if cls == "write2_b32":
        return 8 * i + 4 * ((i >> 4) & 1) + 8 * (i >> 5)
    if cls in ("read2_b64", "read2st64_b64"):
        return (
            8 * i
        )  # a lane's second half is the next lane's first (read2_b64) or 512 bytes on
    if cls == "write2_b64":
        # 16 bytes a lane, every second group of 8 shifted by 8 bytes: in each 16-lane phase the 16 first halves
        # cover 32 banks, and so do the second halves
        return 16 * i + 8 * ((i >> 3) & 1) + 16 * (i >> 4)
    return max(CLASSES[cls][1], CLASSES[cls][2]) * i


def contig(wave, cls):
    return [slot_addr(cls, lane) for lane in range(wave)]


def patterns(wave, cls):
    """[(name, addrs)] in a fixed order (PATTERN_VERSION). Byte addresses inside the probe's LDS array, aligned
    for the class; a write pattern never has two lanes on one dword."""
    op, nbytes, al, w = CLASSES[cls]
    slot = max(nbytes, al)
    out = []

    span = max(slot, footprint(cls))

    def ok(addrs):
        if any(a % al or a < 0 or a + span > PROBE_LDS_BYTES for a in addrs):
            return False
        if op == "write":
            if nbytes < 4:
                # sub-dword: lanes may share a dword, never a byte
                bs = [a + i for a in addrs for i in range(nbytes)]
                return len(bs) == len(set(bs))
            dws = [d for a in addrs for d in lane_dwords(cls, a)]
            return len(dws) == len(set(dws))
        return True

    def add(name, addrs):
        if ok(addrs):
            out.append((name, addrs))

    add("contig", contig(wave, cls))
    for k in (1, 2, 3, 4, 5, 8, 16, 17, 32, 33, 64, 65):
        add("stride%d" % k, [lane * k * 4 for lane in range(wave)])
    # lane l and l ^ j on one address class (8192 bytes apart, a multiple of every period), each other lane on
    # the contiguous class of its pair: doubles every phase that holds both lanes of a pair
    for j in range(1, wave):
        h = j.bit_length() - 1
        low = (1 << h) - 1

        def comp(l):
            return ((l >> (h + 1)) << h) | (l & low)

        add(
            "pair%d" % j,
            [
                (
                    slot_addr(cls, comp(lane))
                    if not (lane >> h) & 1
                    else slot_addr(cls, comp(lane ^ j)) + 8192
                )
                for lane in range(wave)
            ],
        )
    # the same pairs X bytes apart: distinguishes the periods (X = 128: one class on a 128-byte period only)
    for x in (128, 256, 512):
        for j in (1, 2, 4, 8, 16, 32):
            if j >= wave or (wave // 2) * slot > x:
                continue
            h = j.bit_length() - 1
            low = (1 << h) - 1
            addrs = []
            for lane in range(wave):
                p = lane ^ j if (lane >> h) & 1 else lane
                c = ((p >> (h + 1)) << h) | (p & low)
                addrs.append(slot_addr(cls, c) + (x if (lane >> h) & 1 else 0))
            add("pair%d_x%d" % (j, x), addrs)
    if op == "read":
        add("bcast", [0] * wave)
        add("bcast2", [slot_addr(cls, lane >> 1) for lane in range(wave)])
    # row-per-lane reads/writes of a row-major tile, rows of R bytes: plain, padded by one slot, XOR-swizzled in
    # slot-sized chunks with key row % (chunks per row) (std.lds's swizzle)
    for r in (64, 128, 256, 512):
        add("rows%d" % r, [lane * r for lane in range(wave)])
        add("rows%d_pad" % r, [lane * (r + slot) for lane in range(wave)])
        ch = r // slot
        if ch >= 2:
            add(
                "rows%d_xor" % r,
                [lane * r + (lane % ch) * slot for lane in range(wave)],
            )
    # (appended: the list only grows at its end, so recorded data keeps its pattern order)
    # 16-byte copy stores of a 16-bit row-major tile: C chunks of 16 bytes per row, rows P bytes apart, lane l at
    # row l // C, chunk l % C (the store map of a copy plan with 16-byte vectors, e.g. conv_gemm's 16-bit MFMA
    # tiles: P 40 / 72 / 136 with 4 elements of row padding and BK 16 / 32 / 64, 48 / 80 / 144 with 8). As
    # ds_write2_b64 (8-byte rows) and, where the rows are 16-byte aligned, as the ds_write_b128 originals.
    if cls in ("write2_b64", "write_b128"):
        for pitch, chunks in ((40, 2), (48, 2), (72, 4), (80, 4), (136, 8), (144, 8)):
            add(
                "copy16_p%d" % pitch,
                [
                    (lane // chunks) * pitch + (lane % chunks) * 16
                    for lane in range(wave)
                ],
            )
    return out


# write classes the probe also times under load (lds_probe knob load = mfma) and the patterns it uses there
LOAD_CLASSES = ("write2_b64", "write_b128")


def load_patterns(wave, cls):
    """The contiguous pattern, the lane strides 1 / 2 / 4 / 8 and the 16-byte copy-store patterns of `cls`."""
    keep = ("contig", "stride1", "stride2", "stride4", "stride8")
    return [
        (n, a) for n, a in patterns(wave, cls) if n in keep or n.startswith("copy16_")
    ]


def gen_patterns(outdir, models):
    os.makedirs(outdir, exist_ok=True)
    for t in sorted(models):
        m = models[t]
        if t.endswith("-generic"):
            continue
        lines = []
        for cls in CLASSES:
            if cls not in m:
                continue
            for name, addrs in patterns(m["wave"], cls):
                lines.append("%s %s %s" % (cls, name, " ".join(str(a) for a in addrs)))
        if m["wave"] == 64:
            # store issue cost under a busy matrix pipe (lds_probe load = mfma): "<cls>@mfma" on the copy-store
            # patterns, and the MFMAs alone ("mfma_only")
            for cls in LOAD_CLASSES:
                if cls in m:
                    for name, addrs in load_patterns(m["wave"], cls):
                        lines.append(
                            "%s@mfma %s %s"
                            % (cls, name, " ".join(str(a) for a in addrs))
                        )
            lines.append(
                "mfma_only contig %s" % " ".join("0" for _ in range(m["wave"]))
            )
        with open(os.path.join(outdir, t + ".txt"), "w", newline="\n") as f:
            f.write(
                "# jitkc_lds.py patterns v%d %s wave%d\n"
                % (PATTERN_VERSION, t, m["wave"])
            )
            f.write("\n".join(lines) + "\n")


def probe_bundle(outdir, jitkc, models, targets=None, classes=None, load=False):
    """Compiles lds_probe for every class of every (non-generic) target with `jitkc` and writes what the probe host
    reads: co/<gfx>/{manifest.txt, <cls>.co} and patterns/<gfx>.txt. CPU only. load: also the LOAD_CLASSES under
    load ("<cls>@mfma", lds_probe load = mfma) and the MFMA baseline ("mfma_only") on matrix-core wave64 targets.
    """
    import subprocess

    desc = os.path.join(KB, "gpu", "probes", "lds_banks", "lds_probe.jitkcd.json")
    gen_patterns(os.path.join(outdir, "patterns"), models)
    for t in sorted(models):
        if t.endswith("-generic") or (targets and t not in targets):
            continue
        d = os.path.join(outdir, "co", t)
        os.makedirs(d, exist_ok=True)
        lines = []
        jobs = [
            (c, c, "none")
            for c in CLASSES
            if c in models[t] and (not classes or c in classes)
        ]
        if load and models[t]["wave"] == 64:
            jobs += [(c + "@mfma", c, "mfma") for c in LOAD_CLASSES if c in models[t]]
            jobs.append(("mfma_only", "write_b32", "mfma_only"))
        for name, cls, ld in jobs:
            base = os.path.join(d, name.replace("@", "_"))
            r = subprocess.run(
                [
                    jitkc,
                    "compile",
                    desc,
                    "--target",
                    t,
                    "--std-dir",
                    os.path.join(B, "std"),
                    "--knob",
                    "cls=" + cls,
                    "--knob",
                    "load=" + ld,
                    "-o",
                    base,
                ],
                capture_output=True,
                text=True,
            )
            j = json.loads(r.stdout)
            if not j.get("ok"):
                raise ModelError(
                    "lds_probe %s %s: %s"
                    % (t, cls, j.get("diagnostic", r.stderr)[:300])
                )
            meta = json.load(open(base + ".json"))
            off = {p["name"]: p["offset"] for p in meta["params"]}
            lines.append(
                "%s %s.co %s %d %d %d %d %d"
                % (
                    name,
                    os.path.basename(base),
                    meta["symbol"],
                    meta["kernarg_size"],
                    off["out"],
                    off["addrs"],
                    off["iters"],
                    meta["resources"]["wavefront_size"],
                )
            )
            os.remove(base + ".json")
        with open(os.path.join(d, "manifest.txt"), "w", newline="\n") as f:
            f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------- probe data
def load_data(path=DATA):
    if not os.path.exists(path):
        return {}
    return json.load(open(path, encoding="utf-8"))


def ingest(paths, models):
    """Probe JSONL -> {target: {...}}: per class the median time (ms) of each pattern, in generator order."""
    recs = defaultdict(list)
    meta = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            if r.get("kind") == "device":
                meta[r["target"]] = r
                continue
            recs[(r["target"], r["cls"], r["pattern"])].append(r)
    out = {}
    for t in sorted({k[0] for k in recs}):
        wave = models[t]["wave"]
        tgt = {"wave": wave, "pattern_version": PATTERN_VERSION, "classes": {}}
        if t in meta:
            tgt["device"] = {k: meta[t][k] for k in ("product", "cus") if k in meta[t]}
            tgt["date"] = meta[t].get("date", "")
        for cls in CLASSES:
            names = [n for n, _ in patterns(wave, cls)]
            rs = [recs.get((t, cls, n)) for n in names]
            if not any(rs):
                continue
            bad = [
                n
                for n, r in zip(names, rs)
                if r and any(x.get("check") == "FAIL" for x in r)
            ]
            ms = []
            for r in rs:
                if not r:
                    ms.append(None)
                    continue
                v = sorted(x for rr in r for x in rr["ms"])
                ms.append(round(v[len(v) // 2], 5))
            end = recs.get((t, cls, names[0] + "_end"))
            drift = None
            if end and ms[0]:
                v = sorted(x for rr in end for x in rr["ms"])
                drift = round(v[len(v) // 2] / ms[0] - 1.0, 4)
            tgt["classes"][cls] = {
                "iters": rs[0][0]["iters"] if rs[0] else None,
                "ms": ms,
                "check_failed": bad,
                "drift": drift,
            }
        # load variants ("<cls>@mfma", "mfma_only"): the median of each pattern, by name (not a model class)
        for lc in sorted({k[1] for k in recs if k[0] == t and k[1] not in CLASSES}):
            rows = {k[2]: v for k, v in recs.items() if k[0] == t and k[1] == lc}
            tgt.setdefault("load", {})[lc] = {
                "iters": next(iter(rows.values()))[0]["iters"],
                "ms": {
                    n: round(
                        sorted(x for rr in r for x in rr["ms"])[
                            len([x for rr in r for x in rr["ms"]]) // 2
                        ],
                        5,
                    )
                    for n, r in sorted(rows.items())
                },
                "check_failed": sorted(
                    n
                    for n, r in rows.items()
                    if any(x.get("check") == "FAIL" for x in r)
                ),
            }
        out[t] = tgt
    return out


def fit_affine(costs, times):
    """time = a + b * cost, a >= 0 (least squares). Returns a, b, r2, the worst relative residual and the sum of
    squared relative residuals."""
    n = len(costs)
    mx, my = sum(costs) / n, sum(times) / n
    sxx = sum((x - mx) ** 2 for x in costs)
    if sxx == 0:
        return (
            0.0,
            my / mx if mx else 0.0,
            0.0,
            max(abs(y - my) / y for y in times),
            sum(((y - my) / y) ** 2 for y in times),
        )
    b = sum((x - mx) * (y - my) for x, y in zip(costs, times)) / sxx
    a = my - b * mx
    if a < 0:
        a = 0.0
        b = sum(x * y for x, y in zip(costs, times)) / sum(x * x for x in costs)
    pred = [a + b * x for x in costs]
    ss_res = sum((y - p) ** 2 for y, p in zip(times, pred))
    ss_tot = sum((y - my) ** 2 for y in times) or 1e-30
    worst = max(abs(y - p) / y for y, p in zip(times, pred))
    return (
        a,
        b,
        1.0 - ss_res / ss_tot,
        worst,
        sum(((y - p) / y) ** 2 for y, p in zip(times, pred)),
    )


def check_class(row, cls, wave, ms):
    pats = patterns(wave, cls)
    xs, ys, names = [], [], []
    for (name, addrs), t in zip(pats, ms):
        if t is None:
            continue
        xs.append(cost(row, cls, addrs)[0])
        ys.append(t)
        names.append(name)
    a, b, r2, worst, sse = fit_affine(xs, ys)
    return {
        "a": a,
        "b": b,
        "r2": r2,
        "worst": worst,
        "sse": sse,
        "n": len(xs),
        "costs": xs,
        "ms": ys,
        "names": names,
    }


def subspaces(n, within=None):
    """Every subspace of GF(2)^n (as a frozenset of vectors), optionally only those inside `within`."""
    out = {frozenset([0])}
    frontier = [frozenset([0])]
    allowed = set(range(1, 1 << n)) if within is None else set(within)
    while frontier:
        nxt = []
        for s in frontier:
            for v in allowed:
                if v in s:
                    continue
                t = frozenset(s | {x ^ v for x in s})
                if t <= (allowed | {0}) and t not in out:
                    out.add(t)
                    nxt.append(t)
        frontier = nxt
    return out


def masks_for(K, n):
    """Lane masks whose parities separate the cosets of K (a basis of K's annihilator)."""
    ann = [m for m in range(1, 1 << n) if all(parity(m & k) == 0 for k in K)]
    basis = []
    span = {0}
    for m in sorted(ann, key=lambda x: (bin(x).count("1"), x)):
        if m not in span:
            basis.append(m)
            span |= {s ^ m for s in span}
    return sorted(basis, reverse=True)


def fit_target(data_t, models_t):
    """Searches phase subspaces and periods per class; the best fit and the current row's fit."""
    wave = data_t["wave"]
    n = wave.bit_length() - 1
    res = {}
    for cls, d in data_t["classes"].items():
        pats = patterns(wave, cls)
        ms = d["ms"]
        base = ms[0]
        # lane j shares a phase with lane 0 when its pair pattern is clearly slower than the contiguous one (a
        # shared phase doubles every phase's cost): above half way to the slowest pair pattern. Those lanes and 0
        # form the phase subspace; when they do not, the largest subspaces inside them are tried.
        pair = {
            int(nm[4:]): t
            for (nm, _), t in zip(pats, ms)
            if nm.startswith("pair") and "_x" not in nm and t
        }
        top = max(pair.values()) if pair else base
        Ks = {frozenset([0])}
        for frac in (0.25, 0.4, 0.5, 0.6, 0.75):
            cand = [
                j for j, t in sorted(pair.items()) if t >= base + frac * (top - base)
            ]
            whole = frozenset(cand) | {0}
            if all(x ^ y in whole for x in whole for y in whole):
                Ks.add(whole)
            else:
                Ks |= set(
                    sorted(subspaces(n, cand), key=lambda k: (-len(k), sorted(k)))[:16]
                )
        if cls in models_t:
            # the current row's phases too: a throughput floor can hide the pair patterns' doubling
            cm = models_t[cls]["phase"]
            Ks.add(
                frozenset(l for l in range(wave) if phase_of(l, cm) == phase_of(0, cm))
            )
        best = None
        for K in sorted(Ks, key=lambda k: (len(k), sorted(k))):
            masks = masks_for(K, n)
            for period in (64, 128, 256, 512):
                for passes in ((1, 2) if CLASSES[cls][3] in (2, 4) else (1,)):
                    row = {"phase": masks, "period": period, "passes": passes}
                    free = cost(row, cls, pats[0][1])[0]
                    # a throughput floor (the fewest cycles an instruction takes): none, or above the
                    # conflict-free cost
                    for fl in [0] + list(range(free + 1, 4 * free + 1)):
                        row = dict(row, floor=fl)
                        f = check_class(row, cls, wave, ms)
                        key = (f["sse"], f["worst"])
                        if best is None or key < best[0]:
                            best = (key, row, f)
        cur = None
        if cls in models_t:
            cur = check_class(models_t[cls], cls, wave, ms)
        res[cls] = {"best": best[1], "best_fit": best[2], "current": cur}
    return res


# ------------------------------------------------------------------------------------------- std.lds cross-check
STD_GOLDEN = os.path.join(B, "tests", "std", "selftest", "lds_model.jitkc")
GOLDEN_STRIDES = (4, 8, 16, 32, 64, 128, 132, 256, 272, 512)


def golden_block(models):
    """The Lua table tests/std/selftest/lds_model.jitkc checks std.lds.cost against: for every distinct model entry
    (phase, period, passes, dwords a lane, wave), the cycles of the lane-strided patterns lane * GOLDEN_STRIDES[i].
    """
    sigs = {}
    for t in sorted(models):
        m = models[t]
        for cls in CLASSES:
            if cls in STD_SKIP:
                continue
            if cls not in m:
                continue
            r = m[cls]
            key = "%s|%d|%d|%d|%d|%d" % (
                ",".join(str(x) for x in r["phase"]),
                r["period"],
                r["passes"],
                CLASSES[cls][3],
                m["wave"],
                r.get("floor", 0),
            )
            if key not in sigs:
                sigs[key] = [
                    cost(r, cls, [lane * st for lane in range(m["wave"])])[0]
                    for st in GOLDEN_STRIDES
                ]
    lines = [
        "  -- BEGIN GENERATED (kb/tools/jitkc_lds.py --std-golden)",
        "  local STRIDES = {%s}" % ", ".join(str(x) for x in GOLDEN_STRIDES),
        "  local GOLDEN = {",
    ]
    for k in sorted(sigs):
        lines.append('    ["%s"] = {%s},' % (k, ", ".join(str(x) for x in sigs[k])))
    lines += ["  }", "  -- END GENERATED"]
    return "\n".join(lines) + "\n"


def check_golden(models, write=False):
    """True when the generated block of tests/std/selftest/lds_model.jitkc is current (write: regenerate it)."""
    if not os.path.exists(STD_GOLDEN):
        return True  # an installed tree has no tests
    text = open(STD_GOLDEN, encoding="utf-8").read()
    a = text.index("  -- BEGIN GENERATED")
    b = text.index("  -- END GENERATED\n") + len("  -- END GENERATED\n")
    new = text[:a] + golden_block(models) + text[b:]
    if write and new != text:
        with open(STD_GOLDEN, "w", newline="\n") as f:
            f.write(new)
        return True
    return new == text


# ------------------------------------------------------------------------------------------- legacy gfx90a corpus
NB = 32
GFX90A_WRITE_PORT = {"port_banks": 8, "combine": 4}
# gfx90a corpus (rocprofv3 isolation probes): (name, banks, depth, phases, footprint, HW IDX, HW BC)
GFX90A_HISTS = [
    ("b64  fp128 b4  pad0", 4, 8, 2, 128, 16, 12),
    ("b64  fp128 b16 pad8", 16, 2, 2, 128, 8, 4),
    ("b32  fp128 b8  pad0", 8, 8, 2, 128, 32, 28),
    ("b32  fp128 b32 pad8", 32, 2, 2, 128, 8, 4),
    ("b128 fp256 b4  pad0", 4, 8, 4, 256, 16, 8),
    ("b128 fp256 b8  pad8", 8, 4, 4, 256, 16, 8),
    ("b64  fp256 b8  pad0", 8, 8, 2, 256, 32, 24),
    ("b32  fp128 b16 pad0", 16, 8, 2, 128, 32, 28),
]
# (width, tile_free, pad, HW conflicts/access, pad0_depth), f16 elements
GFX90A_PAD_SWEEP = [
    ("b64", 128, 0, 3.0, 8),
    ("b64", 128, 8, 1.0, 8),
    ("b64", 128, 16, 0.0, 8),
    ("b64", 128, 24, 1.0, 8),
    ("b64", 128, 32, 1.0, 8),
    ("b64", 128, 40, 1.0, 8),
    ("b64", 128, 48, 0.0, 8),
    ("b128", 256, 0, 1.0, 8),
    ("b128", 256, 8, 1.0, 8),
    ("b128", 256, 16, 1.0, 8),
    ("b128", 256, 24, 1.0, 8),
    ("b128", 256, 32, 0.0, 8),
    ("b128", 256, 40, 1.0, 8),
    ("b128", 256, 48, 1.0, 8),
    ("b128", 256, 56, 1.0, 8),
    ("b128", 256, 64, 1.0, 8),
    ("b128", 256, 8, 1.0, 16),
    ("b128", 256, 16, 0.0, 16),
    ("b128", 256, 24, 1.0, 16),
    ("b128", 256, 32, 1.0, 16),
    ("b128", 256, 48, 0.0, 16),
]
# (name, {depth: n_banks}, phases, footprint, HW IDX, HW BC): the read port serves each (half-wave, dword) group
GFX90A_READ = [
    ("read2_b32 m2 d1", {1: 32}, 2, 128, 4, 0),
    ("read2_b32 m4 d2", {2: 16}, 2, 128, 8, 4),
    ("read2_b32 m8 d4", {4: 8}, 2, 128, 16, 12),
    ("read2_b32 m16 d8", {8: 4}, 2, 128, 32, 28),
    ("read2_b32 d2 b16 pad0", {2: 16}, 2, 128, 8, 4),
    ("read2_b32 d2 b24 pad4", {1: 16, 2: 8}, 2, 128, 8, 4),
    ("read2_b32 d2 b20 pad2", {1: 8, 2: 12}, 2, 128, 8, 4),
    ("read2_b32 d2 b28 pad6", {1: 24, 2: 4}, 2, 128, 8, 4),
]
# kb/gpu/gfx1151.md, probe lds_banks: (class, lane stride in dwords, conflict degree, time vs stride 1 or None)
GFX1151_READ = [
    ("read_b32", 1, 1, 1.0),
    ("read_b32", 4, 4, 1.9),
    ("read_b32", 8, 8, 3.7),
    ("read_b32", 16, 16, 7.1),
    ("read_b32", 32, 32, 13.8),
    ("read_b32", 33, 1, None),
    ("read_b128", 4, 1, None),
    ("read_b128", 8, 2, None),
    ("read_b64", 2, 1, None),
    ("read_b64", 4, 2, None),
]
# rocKE golden cases (platform/tests/analysis/test_lds_profile_*.py): (target, class, ((lane, byte address)...),
# expected) for the active lanes only
ROCKE_GOLDEN = [
    ("gfx90a", "read_b32", ((0, 0), (1, 128)), "conflict"),
    ("gfx90a", "read_b32", ((0, 0), (1, 4)), "normal"),
    ("gfx90a", "read_b32", ((0, 0), (1, 0)), "broadcast"),
    ("gfx90a", "read_b32", ((0, 0), (32, 128)), "normal"),
    ("gfx90a", "read_b64", ((0, 0), (16, 128)), "normal"),
    ("gfx90a", "write_b64", ((0, 0), (16, 128)), "normal"),
    ("gfx90a", "read_b128", ((0, 0), (8, 128)), "normal"),
    ("gfx90a", "write_b128", ((0, 0), (8, 128)), "normal"),
    ("gfx90a", "read_b128", ((0, 0), (4, 128)), "normal"),
    ("gfx90a", "write_b128", ((0, 0), (4, 128)), "conflict"),
    ("gfx90a", "read_b32", ((0, 0), (1, 128), (2, 256), (3, 384)), "conflict"),
    ("gfx942", "read_b32", ((0, 0), (1, 128), (2, 256), (3, 384)), "conflict"),
    ("gfx942", "read_b32", ((0, 0), (1, 4), (2, 8), (3, 12)), "normal"),
    ("gfx942", "read_b32", ((0, 0), (32, 128)), "normal"),
    ("gfx950", "read_b64", ((0, 0), (1, 128)), "normal"),
    ("gfx950", "write_b64", ((0, 0), (1, 128)), "conflict"),
    ("gfx950", "read_b128", ((0, 0), (1, 128)), "normal"),
    ("gfx950", "write_b128", ((0, 0), (1, 128)), "conflict"),
    ("gfx950", "read_b64", ((0, 0), (1, 256)), "conflict"),
    ("gfx950", "read_b128", ((0, 0), (1, 256)), "conflict"),
    ("gfx950", "read_b64", ((0, 0), (16, 256)), "conflict"),
    ("gfx950", "write_b64", ((0, 0), (16, 128)), "normal"),
    ("gfx950", "read_b128", ((0, 0), (4, 256)), "normal"),
    ("gfx950", "write_b128", ((0, 0), (4, 128)), "conflict"),
    ("gfx950", "read_b128", ((0, 0), (12, 256)), "conflict"),
    ("gfx90a", "read_b128", ((0, 0), (12, 256)), "normal"),
    ("gfx1201", "read_b64", ((0, 0), (1, 128)), "conflict"),
    ("gfx1201", "read_b64", ((0, 0), (16, 128)), "normal"),
    ("gfx1201", "read_b64", ((0, 0), (1, 8)), "normal"),
    ("gfx1201", "read_b32", ((0, 0), (31, 128)), "conflict"),
    ("gfx1201", "write_b32", ((0, 0), (31, 128)), "conflict"),
    ("gfx1201", "read_b128", ((0, 0), (7, 128)), "conflict"),
    ("gfx1201", "read_b128", ((0, 0), (8, 128)), "normal"),
    ("gfx1201", "write_b96", ((0, 0), (7, 128)), "conflict"),
    ("gfx1201", "write_b96", ((0, 0), (8, 128)), "normal"),
]


def served_phase(banks_used, max_depth):
    a = GFX90A_WRITE_PORT
    return min(banks_used, a["port_banks"]) * max_depth / min(banks_used, a["combine"])


def simulate_write_hist(hists, footprint):
    by_hw = defaultdict(dict)
    for (hw, ph), h in hists.items():
        by_hw[hw][ph] = served_phase(len(h), max(h.values())) if h else 0.0
    served = round(sum(max(p.values() or [0.0]) for p in by_hw.values()))
    productive = -(-footprint // NB)
    return {"IDX": served, "BC": served - productive, "productive": productive}


def simulate_read_hist(hists, footprint):
    served = sum(max(h.values()) for h in hists.values() if h)
    productive = -(-footprint // NB)
    return {"IDX": served, "BC": served - productive, "productive": productive}


def predict_pad_sweep(stride_dwords, width, pad0_depth):
    W = WIDTH[width] // 4
    s = stride_dwords % NB
    unit = NB * W // pad0_depth
    if unit and s % unit == 0 and (s // unit) % 2 == 1:
        return 0.0
    if width == "b64" and s == 0:
        return 3.0
    return 1.0


def recommend_pad(tile_free, width, pad0_depth, dtype_bytes):
    per_dword = 4 // dtype_bytes
    align = WIDTH[width] // 4 * per_dword
    for pad in range(0, NB * per_dword + 1, align):
        if predict_pad_sweep((tile_free + pad) // per_dword, width, pad0_depth) == 0.0:
            return pad
    return None


# ------------------------------------------------------------------------------------------- self-test
def self_test(verbose=True, models=None, data=None):
    ok = True

    def row(good, text):
        nonlocal ok
        ok &= bool(good)
        if verbose or not good:
            print("%s %s" % ("OK  " if good else "FAIL", text))

    try:
        models = models if models is not None else load_models()
    except (ModelError, ValueError, OSError) as e:
        row(False, "std/target.lua LDS block: %s" % e)
        return False
    data = data if data is not None else load_data()
    # 1. rows well formed
    for t, m in sorted(models.items()):
        good = m.get("wave") in (32, 64)
        for c in CLASSES:
            if c not in m:
                continue
            r = m[c]
            good &= isinstance(r.get("phase"), list) and all(
                isinstance(x, int) and 0 < x < m["wave"] for x in r["phase"]
            )
            good &= r.get("period") in (64, 128, 256, 512) and r["passes"] in (1, 2)
            good &= isinstance(r.get("floor", 0), int) and r.get("floor", 0) >= 0
            good &= r["label"].split("(")[0] in ("VERIFIED", "SOURCED", "UNVERIFIED")
            good &= r["passes"] == 1 or CLASSES[c][3] % r["passes"] == 0
            # an entry not probed yet carries an UNVERIFIED label
            good &= not r.get("pending") or r["label"].startswith("UNVERIFIED")
        good &= all(
            c in m
            for c in (
                "read_b32",
                "read_b64",
                "read_b128",
                "write_b32",
                "write_b64",
                "write_b128",
            )
        )
        row(
            good,
            "%s: model row well formed (wave %s, %d classes)"
            % (t, m.get("wave"), sum(c in m for c in CLASSES)),
        )
    # 2. rocKE golden cases
    for t, cls, pairs, want in ROCKE_GOLDEN:
        got = classify(models[t][cls], cls, pairs)
        row(
            got == want,
            "rocKE golden %s %s %s: %s (rocKE %s)" % (t, cls, list(pairs), got, want),
        )
    # 3. gfx1151 probe corpus
    times = []
    for cls, stride, degree, t in GFX1151_READ:
        r = analyze(models, "gfx1151", cls, [lane * stride * 4 for lane in range(32)])
        row(
            r["max_depth"] == degree,
            "gfx1151 %s lane stride %d dwords: degree %d (KB %d)"
            % (cls, stride, r["max_depth"], degree),
        )
        if t is not None:
            times.append((r["cycles"], t))
    a, b, r2, worst, _ = fit_affine([x for x, _ in times], [y for _, y in times])
    row(r2 > 0.99, "gfx1151 probe times linear in predicted cost: r^2 = %.4f" % r2)
    # 4. gfx90a rocprof corpus
    for name, banks, depth, nph, fp, hidx, hbc in GFX90A_HISTS:
        hists = {
            (hw, ph): {b: depth for b in range(banks)}
            for hw in range(2)
            for ph in range(nph)
        }
        r = simulate_write_hist(hists, fp)
        row(
            r["IDX"] == hidx and r["BC"] == hbc,
            "gfx90a write-port counters %s: IDX %d/%d BC %d/%d"
            % (name, r["IDX"], hidx, r["BC"], hbc),
        )
    for w, tf, pad, hw, d0 in GFX90A_PAD_SWEEP:
        sim = predict_pad_sweep((tf + pad) // 2, w, d0)
        row(
            sim == hw,
            "gfx90a pad sweep %s tf%d pad%d depth%d: %.1f/%.1f"
            % (w, tf, pad, d0, sim, hw),
        )
    for name, dist, nph, fp, hidx, hbc in GFX90A_READ:
        hists = {}
        for g in range(2):
            for ph in range(nph):
                h, b_ = {}, 0
                for depth, n in sorted(dist.items()):
                    for _ in range(n):
                        h[b_] = depth
                        b_ += 1
                hists[(g, ph)] = h
        r = simulate_read_hist(hists, fp)
        row(
            r["IDX"] == hidx and r["BC"] == hbc,
            "gfx90a read port %s: IDX %d/%d BC %d/%d"
            % (name, r["IDX"], hidx, r["BC"], hbc),
        )
        # the same corpus at address level through the read2_b32 row: lanes placed on banks with the row's
        # depths (offset0), offset1 the next dword (the same depths one bank over), both half-waves alike
        addrs, b_ = [], 0
        for depth, n in sorted(dist.items()):
            for _ in range(n):
                addrs += [(b_ + 32 * k) * 4 for k in range(depth)]
                b_ += 1
        c, _ = cost(models["gfx90a"]["read2_b32"], "read2_b32", addrs + addrs)
        row(
            c == hidx,
            "gfx90a read2_b32 row, %s at address level: %d cycles (HW IDX %d)"
            % (name, c, hidx),
        )
    row(
        recommend_pad(128, "b64", 8, 2) == 16
        and recommend_pad(256, "b128", 16, 2) == 16,
        "gfx90a recommend_pad: b64 tf128 -> +16, b128 tf256 depth16 -> +16 (the measured fixes)",
    )
    try:
        analyze(models, "gfx1100", "write_b32", list(range(0, 128, 4)))
        row(False, "an UNVERIFIED row is refused (gfx1100 write_b32)")
    except ModelError:
        row(True, "an UNVERIFIED row is refused (gfx1100 write_b32)")
    row(
        check_golden(models),
        "tests/std/selftest/lds_model.jitkc golden table is current (--std-golden regenerates it)",
    )
    # 5. probe data
    for t, m in sorted(models.items()):
        for cls in CLASSES:
            if cls not in m or "jitkc_lds_data" not in m[cls]["label"]:
                continue
            d = data.get(t, {}).get("classes", {}).get(cls)
            if d is None:
                row(
                    False,
                    "%s %s is %s but has no probe data in kb/tools/jitkc_lds_data.json"
                    % (t, cls, m[cls]["label"]),
                )
                continue
            if data[t].get("pattern_version") != PATTERN_VERSION:
                row(
                    False,
                    "%s probe data has pattern version %s (tool: %d)"
                    % (t, data[t].get("pattern_version"), PATTERN_VERSION),
                )
                continue
            f = check_class(m[cls], cls, m["wave"], d["ms"])
            drift = d.get("drift") or 0.0
            good = (
                f["worst"] <= FIT_TOL
                and f["r2"] >= FIT_R2
                and not d.get("check_failed")
                and abs(drift) <= DRIFT_TOL
            )
            row(
                good,
                "%s %s probe: %d patterns, time = %.4f + %.4f * cycles ms, r^2 %.4f, worst %.1f%%, drift %.1f%%%s"
                % (
                    t,
                    cls,
                    f["n"],
                    f["a"],
                    f["b"],
                    f["r2"],
                    100 * f["worst"],
                    100 * drift,
                    (
                        ""
                        if not d.get("check_failed")
                        else ", address check failed: %s" % d["check_failed"]
                    ),
                ),
            )
    if verbose:
        print(
            "GATE:",
            "PASS" if ok else "FAIL - do not trust any number this model produces",
        )
    return ok


# ------------------------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--models",
        action="store_true",
        help="print every target's model rows and labels",
    )
    p.add_argument(
        "--gen-patterns",
        metavar="DIR",
        help="write the probe's pattern files (one per target)",
    )
    p.add_argument(
        "--ingest",
        nargs="+",
        metavar="JSONL",
        help="probe result files -> data (printed, or --write)",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="with --ingest: merge into kb/tools/jitkc_lds_data.json",
    )
    p.add_argument(
        "--fit",
        metavar="TARGET",
        help="search the model that best explains a target's probe data",
    )
    p.add_argument(
        "--std-golden",
        action="store_true",
        help="regenerate tests/std/selftest/lds_model.jitkc's table",
    )
    p.add_argument(
        "--probe-bundle",
        metavar="DIR",
        help="compile the probe's code objects and patterns (with --jitkc)",
    )
    p.add_argument("--jitkc", help="the jitkc executable (--probe-bundle)")
    p.add_argument(
        "--targets",
        help="comma-separated targets (--probe-bundle; default: every non-generic row)",
    )
    p.add_argument(
        "--classes",
        help="comma-separated access classes (--probe-bundle; default: every class of the row)",
    )
    p.add_argument(
        "--load",
        action="store_true",
        help="--probe-bundle: also time the write classes under load (lds_probe load = mfma) and the MFMA baseline",
    )
    p.add_argument("--arch")
    p.add_argument("--cls", choices=sorted(CLASSES))
    p.add_argument("--op", choices=["read", "write", "read2", "write2"])
    p.add_argument("--width", choices=sorted(WIDTH))
    p.add_argument(
        "--lane-addr",
        help="byte address of each lane, an expression over `lane` (jitkc_run.expr)",
    )
    p.add_argument(
        "--addrs",
        help="JSON list of byte addresses, one per lane (null: inactive lane)",
    )
    p.add_argument(
        "--allow-unverified",
        action="store_true",
        help="price an UNVERIFIED row (labelled)",
    )
    p.add_argument(
        "--pad-sweep",
        action="store_true",
        help="gfx90a K-aliased store: conflict-free pad (counter rule)",
    )
    p.add_argument("--tile-free", type=int)
    p.add_argument("--pad0-depth", type=int)
    p.add_argument("--dtype", choices=["f16", "bf16", "f32"])
    a = p.parse_args()
    if a.self_test:
        return 0 if self_test() else 1
    models = load_models()
    if a.gen_patterns:
        gen_patterns(a.gen_patterns, models)
        return 0
    if a.std_golden:
        check_golden(models, write=True)
        return 0
    if a.probe_bundle:
        if not a.jitkc:
            p.error("--probe-bundle needs --jitkc")
        probe_bundle(
            a.probe_bundle,
            a.jitkc,
            models,
            a.targets.split(",") if a.targets else None,
            a.classes.split(",") if a.classes else None,
            a.load,
        )
        return 0
    if a.ingest:
        new = ingest(a.ingest, models)
        if a.write:
            # a run of some classes adds them to the target's data: the other classes keep theirs
            data = load_data()
            for t, v in new.items():
                if t in data:
                    # the target's date and device stay those of its first run; each added class records its own
                    old = dict(data[t]["classes"])
                    for c, d in v["classes"].items():
                        old[c] = dict(
                            d, date=v.get("date", ""), device=v.get("device", {})
                        )
                    load = dict(data[t].get("load", {}))
                    for c, d in v.get("load", {}).items():
                        load[c] = dict(
                            d, date=v.get("date", ""), device=v.get("device", {})
                        )
                    v = dict(data[t], classes=old)
                    if load:
                        v["load"] = load
                data[t] = v
            with open(DATA, "w", newline="\n") as f:
                json.dump(
                    {k: data[k] for k in sorted(data)}, f, indent=1, sort_keys=True
                )
                f.write("\n")
        else:
            print(json.dumps(new, indent=1, sort_keys=True))
        return 0
    if a.fit:
        data = load_data()
        if a.fit not in data:
            print("no probe data for %s" % a.fit, file=sys.stderr)
            return 2
        res = fit_target(data[a.fit], models.get(a.fit, {}))
        for cls, r in res.items():
            bf, cur = r["best_fit"], r["current"]
            print(
                "%s %s: best phase %s period %d passes %d floor %d: r^2 %.4f worst %.1f%% | current row: %s"
                % (
                    a.fit,
                    cls,
                    r["best"]["phase"],
                    r["best"]["period"],
                    r["best"]["passes"],
                    r["best"]["floor"],
                    bf["r2"],
                    100 * bf["worst"],
                    (
                        "none"
                        if cur is None
                        else "r^2 %.4f worst %.1f%%" % (cur["r2"], 100 * cur["worst"])
                    ),
                )
            )
        return 0
    if a.models:
        for t in sorted(models):
            for c in CLASSES:
                if c in models[t]:
                    r = models[t][c]
                    print(
                        "%-14s %-14s phase %-14s period %3d passes %d floor %2d  %s"
                        % (
                            t,
                            c,
                            r["phase"],
                            r["period"],
                            r["passes"],
                            r.get("floor", 0),
                            r["label"],
                        )
                    )
        return 0
    if not self_test(verbose=False, models=models):
        print(
            "jitkc-lds: the model fails its own gate; refusing to price anything",
            file=sys.stderr,
        )
        return 1
    try:
        if a.pad_sweep:
            if a.arch != "gfx90a" or not (
                a.width and a.tile_free and a.pad0_depth and a.dtype
            ):
                p.error(
                    "--pad-sweep needs --arch gfx90a --width --tile-free --pad0-depth --dtype (no defaults)"
                )
            db = 4 if a.dtype == "f32" else 2
            out = {
                "arch": a.arch,
                "width": a.width,
                "tile_free": a.tile_free,
                "pad0_depth": a.pad0_depth,
                "recommended_pad": recommend_pad(
                    a.tile_free, a.width, a.pad0_depth, db
                ),
                "sweep": {
                    pd: predict_pad_sweep(
                        (a.tile_free + pd) // (4 // db), a.width, a.pad0_depth
                    )
                    for pd in range(0, 65, 8)
                },
                "verdict": "SIMULATED (gfx90a stripe rule, validated on a rocprof pad sweep)",
            }
        else:
            cls = a.cls
            if not cls and a.op and a.width:
                cls = (
                    ("%s_%s" % (a.op, a.width))
                    if a.op in ("read", "write")
                    else "%s_b32" % a.op
                )
            if not (a.arch and cls and (a.lane_addr or a.addrs)):
                p.error(
                    "--arch, --cls (or --op and --width) and --lane-addr/--addrs are required (no defaults)"
                )
            if cls not in CLASSES:
                p.error("unknown class %s (classes: %s)" % (cls, ", ".join(CLASSES)))
            if a.addrs:
                addrs = json.loads(a.addrs)
            else:
                from jitkc_run import expr

                wave = models.get(a.arch, {}).get("wave", 32)
                addrs = [
                    int(expr.evaluate(a.lane_addr, {"lane": lane}))
                    for lane in range(wave)
                ]
            out = analyze(models, a.arch, cls, addrs, a.allow_unverified)
    except ModelError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
