#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""jitkc-lds: LDS bank-conflict predictor for one LDS instruction's per-lane byte addresses (no GPU).

  jitkc_lds.py --arch gfx1151 --op read --width b128 --lane-addr "lane * 16"            # one access pattern
  jitkc_lds.py --arch gfx90a --op write --width b64 --pad-sweep --tile-free 128 --pad0-depth 8 --dtype f16
  jitkc_lds.py --self-test                                                              # both arches' corpora

Derived from rocKE platform/python/rocke/helpers/tiling/lds_conflict.py (the model and its gfx90a corpus,
not the probe/rocprof/renderer machinery). Models:
- gfx90a WRITE port (validated bit-exact against rocprof): per (half-wave, dword phase)
  served = min(banks_used, 8) * max_depth / min(banks_used, 4); phases pipeline (max per half-wave);
  BC = served - ceil(footprint_dwords / 32). Plus the pad-sweep stripe rule for K-aliased stores.
- gfx90a READ port: max depth per served group, summed over groups.
- gfx1151 READ port (kb/gpu/gfx1151.md "LDS banks", probe lds_banks): 32 banks x 4 B; one served group is
  the lanes that together move 128 bytes (b32: 32 lanes, b64: 16, b128: 8); cost = sum over groups of the
  max number of distinct dwords on one bank. gfx1151 STORES are UNVERIFIED (the probe measures loads):
  the tool refuses to price them.
Every result carries its verdict: SIMULATED (a model validated on that arch's own corpus) — never a measurement.
The self-test is the gate: a model that does not reproduce its arch's corpus prices nothing.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tools",
    ),
)

NB = 32
ARCHS = {
    "gfx90a": {
        "wave": 64,
        "half": 32,
        "port_banks": 8,
        "combine": 4,
        "write": True,
        "read": True,
    },
    "gfx1151": {"wave": 32, "half": None, "write": False, "read": True},
}
WIDTH = {"b32": 1, "b64": 2, "b128": 4}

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
# (name, {depth: n_banks}, phases, footprint, HW IDX, HW BC)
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
# kb/gpu/gfx1151.md, probe lds_banks: (width, lane stride in dwords, conflict degree the KB states, time vs stride 1 or None)
GFX1151_READ = [
    ("b32", 1, 1, 1.0),
    ("b32", 4, 4, 1.9),
    ("b32", 8, 8, 3.7),
    ("b32", 16, 16, 7.1),
    ("b32", 32, 32, 13.8),
    ("b32", 33, 1, None),
    ("b128", 4, 1, None),
    ("b128", 8, 2, None),
    ("b64", 2, 1, None),
    ("b64", 4, 2, None),
]


class ModelError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------- write port (gfx90a)
def served_phase(banks_used, max_depth, a):
    return min(banks_used, a["port_banks"]) * max_depth / min(banks_used, a["combine"])


def simulate_write_hist(hists, footprint, a):
    by_hw = defaultdict(dict)
    for (hw, ph), h in hists.items():
        by_hw[hw][ph] = served_phase(len(h), max(h.values()), a) if h else 0.0
    served = round(sum(max(p.values() or [0.0]) for p in by_hw.values()))
    productive = -(-footprint // NB)
    return {"IDX": served, "BC": served - productive, "productive": productive}


def predict_pad_sweep(stride_dwords, width, pad0_depth):
    W = WIDTH[width]
    s = stride_dwords % NB
    unit = NB * W // pad0_depth
    if unit and s % unit == 0 and (s // unit) % 2 == 1:
        return 0.0
    if width == "b64" and s == 0:
        return 3.0
    return 1.0


def recommend_pad(tile_free, width, pad0_depth, dtype_bytes):
    per_dword = 4 // dtype_bytes
    align = WIDTH[width] * per_dword
    for pad in range(0, NB * per_dword + 1, align):
        if predict_pad_sweep((tile_free + pad) // per_dword, width, pad0_depth) == 0.0:
            return pad
    return None


# ------------------------------------------------------------------------------------------- read port
def read_hists(addrs, width, arch):
    """Per served group (and dword phase), {bank: distinct dwords}. addrs: byte address per lane."""
    W = WIDTH[width]
    a = ARCHS[arch]
    if arch == "gfx1151":
        group = 32 // W  # lanes moving 128 bytes together
        phases = 1
    else:
        group, phases = a["half"], W
    hists = {}
    for g0 in range(0, len(addrs), group):
        for ph in range(phases):
            seen = defaultdict(set)
            for lane in range(g0, min(g0 + group, len(addrs))):
                dws = [addrs[lane] // 4 + i for i in range(W)]
                for d in (dws if arch == "gfx1151" else [dws[ph]]):
                    seen[d % NB].add(d)
            hists[(g0, ph)] = {b: len(s) for b, s in seen.items()}
    return hists


def simulate_read(hists, footprint):
    served = sum(max(h.values()) for h in hists.values() if h)
    productive = -(-footprint // NB)
    return {"IDX": served, "BC": served - productive, "productive": productive}


def analyze(arch, op, width, addrs):
    a = ARCHS.get(arch)
    if a is None:
        raise ModelError(
            "no LDS model for %s (models: %s); validate one with a probe first"
            % (arch, ", ".join(ARCHS))
        )
    if not a[op]:
        raise ModelError(
            "%s %s conflicts are UNVERIFIED (kb/gpu/%s.md: the probe measures loads only); no number is given"
            % (arch, op, arch)
        )
    if len(addrs) != a["wave"]:
        raise ModelError("%d lane addresses for a wave of %d" % (len(addrs), a["wave"]))
    W = WIDTH[width]
    footprint = len({x // 4 + i for x in addrs for i in range(W)})
    if op == "read":
        h = read_hists(addrs, width, arch)
        r = simulate_read(h, footprint)
        r["max_depth"] = max(max(v.values()) for v in h.values() if v)
    else:
        h = {}
        for hw in range(0, a["wave"], a["half"]):
            for ph in range(W):
                seen = defaultdict(set)
                for lane in range(hw, hw + a["half"]):
                    d = addrs[lane] // 4 + ph
                    seen[d % NB].add(d)
                h[(hw, ph)] = {b: len(s) for b, s in seen.items()}
        r = simulate_write_hist(h, footprint, a)
        r["max_depth"] = max(max(v.values()) for v in h.values() if v)
    r["conflicts_per_access"] = r["BC"] / r["productive"] if r["productive"] else 0.0
    r.update(
        arch=arch,
        op=op,
        width=width,
        verdict="SIMULATED (model validated on %s's own corpus; not a measurement)"
        % arch,
    )
    return r


# ------------------------------------------------------------------------------------------- self-test
def self_test(verbose=True):
    ok = True

    def row(good, text):
        nonlocal ok
        ok &= good
        if verbose:
            print("%s %s" % ("OK  " if good else "FAIL", text))

    a = ARCHS["gfx90a"]
    for name, banks, depth, nph, fp, hidx, hbc in GFX90A_HISTS:
        hists = {
            (hw, ph): {b: depth for b in range(banks)}
            for hw in range(2)
            for ph in range(nph)
        }
        r = simulate_write_hist(hists, fp, a)
        row(
            r["IDX"] == hidx and r["BC"] == hbc,
            "gfx90a write %s: IDX %d/%d BC %d/%d"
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
                h, b = {}, 0
                for depth, n in sorted(dist.items()):
                    for _ in range(n):
                        h[b] = depth
                        b += 1
                hists[(g, ph)] = h
        r = simulate_read(hists, fp)
        row(
            r["IDX"] == hidx and r["BC"] == hbc,
            "gfx90a read %s: IDX %d/%d BC %d/%d" % (name, r["IDX"], hidx, r["BC"], hbc),
        )
    times = []
    for w, stride, degree, t in GFX1151_READ:
        addrs = [lane * stride * 4 for lane in range(32)]
        r = analyze("gfx1151", "read", w, addrs)
        row(
            r["max_depth"] == degree,
            "gfx1151 read %s lane stride %d dwords: degree %d (KB %d)"
            % (w, stride, r["max_depth"], degree),
        )
        if t is not None:
            times.append((r["IDX"], t))
    # the KB's timings are linear in the predicted cost (probe: "time grows linearly with conflict degree")
    n = len(times)
    mx, my = sum(x for x, _ in times) / n, sum(y for _, y in times) / n
    sxy = sum((x - mx) * (y - my) for x, y in times)
    r2 = (
        sxy
        * sxy
        / (sum((x - mx) ** 2 for x, _ in times) * sum((y - my) ** 2 for _, y in times))
    )
    row(r2 > 0.99, "gfx1151 probe times linear in predicted cost: r^2 = %.4f" % r2)
    try:
        analyze("gfx1151", "write", "b32", list(range(0, 128, 4)))
        row(False, "gfx1151 stores refused (UNVERIFIED)")
    except ModelError:
        row(True, "gfx1151 stores refused (UNVERIFIED)")
    row(
        recommend_pad(128, "b64", 8, 2) == 16
        and recommend_pad(256, "b128", 16, 2) == 16,
        "gfx90a recommend_pad: b64 tf128 -> +16, b128 tf256 depth16 -> +16 (the measured fixes)",
    )
    if verbose:
        print(
            "GATE:",
            "PASS" if ok else "FAIL - do not trust any number this model produces",
        )
    return ok


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--arch")
    p.add_argument("--op", choices=["read", "write"])
    p.add_argument("--width", choices=sorted(WIDTH))
    p.add_argument(
        "--lane-addr",
        help="byte address of each lane, an expression over `lane` (jitkc_run.expr), e.g. 'lane * 16'",
    )
    p.add_argument("--addrs", help="JSON list of byte addresses, one per lane")
    p.add_argument(
        "--pad-sweep",
        action="store_true",
        help="gfx90a K-aliased store: conflict-free pad for a row of --tile-free elems",
    )
    p.add_argument("--tile-free", type=int)
    p.add_argument("--pad0-depth", type=int)
    p.add_argument("--dtype", choices=["f16", "bf16", "f32"])
    a = p.parse_args()
    if a.self_test:
        return 0 if self_test() else 1
    if not self_test(verbose=False):
        print(
            "jitkc-lds: the model fails its own corpus; refusing to price anything",
            file=sys.stderr,
        )
        return 1
    try:
        if a.pad_sweep:
            if a.arch != "gfx90a" or not (
                a.width and a.tile_free and a.pad0_depth and a.dtype
            ):
                p.error(
                    "--pad-sweep needs --arch gfx90a --width --tile-free --pad0-depth --dtype (no defaults: each changes the answer)"
                )
            db = 4 if a.dtype == "f32" else 2
            pad = recommend_pad(a.tile_free, a.width, a.pad0_depth, db)
            out = {
                "arch": a.arch,
                "width": a.width,
                "tile_free": a.tile_free,
                "pad0_depth": a.pad0_depth,
                "recommended_pad": pad,
                "sweep": {
                    pd: predict_pad_sweep(
                        (a.tile_free + pd) // (4 // db), a.width, a.pad0_depth
                    )
                    for pd in range(0, 65, 8)
                },
                "verdict": "SIMULATED (gfx90a stripe rule, validated on a rocprof pad sweep)",
            }
        else:
            if not (a.arch and a.op and a.width and (a.lane_addr or a.addrs)):
                p.error(
                    "--arch, --op, --width and --lane-addr/--addrs are required (no defaults)"
                )
            if a.addrs:
                addrs = json.loads(a.addrs)
            else:
                from jitkc_run import expr

                wave = ARCHS.get(a.arch, {}).get("wave", 32)
                addrs = [
                    int(expr.evaluate(a.lane_addr, {"lane": lane}))
                    for lane in range(wave)
                ]
            out = analyze(a.arch, a.op, a.width, addrs)
    except ModelError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
