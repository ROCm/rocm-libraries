#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ISA rules (tools/golden.py check_isa, kb/tools/kernel_policy.py), the MFMA operand counts and the MFMA dependency
hazard counts (hazard.valu_to_mfma, hazard.mfma_to_valu) of isa_stats.

1. Units on a hand-written listing: each selector (count, glob of counts, mnemonic, match) and scope (kernel,
   each_loop, loop[N]), min and max, a rule that finds no loop, the failure text (kernel, target, rule, observed
   value), MFMA operand register files and AGPR moves, and the test-file validation of malformed rules. The SGPR
   cap guard (golden.check_sgpr_growth) on planted golden / new entries, and the lane read / write counts.
2. Mutations through golden.py on gemm_blocks (gfx942): its own rules pass; a planted rule the ISA breaks fails;
   a planted kernel change (the default K tile halved) fails its real rules.

  python3 tests/unit/check_isa_rules.py <build-dir>
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
sys.path.insert(0, os.path.join(B, "kb", "tools"))
import golden  # noqa: E402
import isa_stats  # noqa: E402
import kernel_policy  # noqa: E402

LISTING = """\
k:
\ts_load_dwordx4 s[0:3], s[4:5], 0x0
\tv_accvgpr_write_b32 a0, 0
\tscratch_store_dword off, v1, s0
.LBB0_1:                                ; =>This Inner Loop Header: Depth=1
\tbuffer_load_dwordx4 v[4:7], v0, s[0:3], 0 offen nt
\tds_read_b64 v[8:9], v2
\tds_read_b32 v10, v3
\ts_waitcnt vmcnt(0) lgkmcnt(0)
\tv_mfma_f32_32x32x8_f16 a[0:15], v[8:9], v[4:5], a[0:15]
\tv_mfma_f32_32x32x8_f16 v[16:31], v[8:9], v[6:7], 0 cbsz:1 abid:0 blgp:2
\tv_accvgpr_read_b32 v40, a0
\ts_cbranch_scc1 .LBB0_1
\ts_endpgm
"""


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    bad = 0

    def expect(name, ok, detail=""):
        nonlocal bad
        bad += not ok
        print(
            "%s %s%s"
            % (
                "PASS" if ok else "FAIL",
                name,
                (": " + detail) if detail and not ok else "",
            )
        )

    tmp = tempfile.mkdtemp(prefix="jitkc-isa-rules-")
    try:
        s = os.path.join(tmp, "k.s")
        open(s, "w", newline="\n").write(LISTING)
        k = isa_stats.parse(s, text=True)["k"]
        loop = k["inner_loops"][0]["counts"]
        # MFMA dependency hazards (isa_stats.hazards; the waits std.mfma keeps around inline-assembly MFMAs)
        mf = ("v_mfma_f32_32x32x8_f16", "a[0:15], v[2:3], v[4:5], a[0:15]")
        cases = [
            (
                "VALU write then MFMA SrcC, no wait",
                [("v_accvgpr_write_b32", "a0, 0"), mf],
                (1, 0),
            ),
            (
                "VALU write, s_nop 1, MFMA",
                [("v_accvgpr_write_b32", "a0, 0"), ("s_nop", "1"), mf],
                (0, 0),
            ),
            (
                "v_perm operand then MFMA SrcA",
                [("v_perm_b32", "v3, v8, v9, s4"), mf],
                (1, 0),
            ),
            (
                "LDS load operand then MFMA",
                [("ds_read_b64", "v[2:3], v1"), ("s_waitcnt", "lgkmcnt(0)"), mf],
                (0, 0),
            ),
            (
                "accumulation chain (SrcC forwarding)",
                [mf, ("v_mfma_f32_32x32x8_f16", "a[0:15], v[6:7], v[4:5], a[0:15]")],
                (0, 0),
            ),
            (
                "MFMA result read after 8 waits",
                [mf, ("s_nop", "7"), ("v_accvgpr_read_b32", "v9, a3")],
                (0, 1),
            ),
            (
                "MFMA result read after 24 waits",
                [mf] + [("s_nop", "7")] * 3 + [("v_accvgpr_read_b32", "v9, a3")],
                (0, 0),
            ),
        ]
        for name, insts, want in cases:
            got = isa_stats.hazards(insts, "gfx942")
            expect("hazard: " + name, got == want, "%s != %s" % (got, want))
        expect(
            "hazard: gfx950 32-cycle result read needs 12 waits",
            isa_stats.hazards(
                [mf] + [("s_nop", "10")] + [("v_accvgpr_read_b32", "v9, a3")], "gfx950"
            )
            == (0, 1)
            and isa_stats.hazards(
                [mf] + [("s_nop", "10")] + [("v_accvgpr_read_b32", "v9, a3")], "gfx942"
            )
            == (0, 0),
        )
        # MFMA operands by register file, AGPR moves
        expect(
            "dst agpr / vgpr",
            loop.get("matrix.dst.agpr") == 1 and loop.get("matrix.dst.vgpr") == 1,
            str(loop),
        )
        expect(
            "srcC agpr / const",
            loop.get("matrix.srcc.agpr") == 1 and loop.get("matrix.srcc.const") == 1,
        )
        expect(
            "srcA/B vgpr",
            loop.get("matrix.srcab.vgpr") == 4 and "matrix.srcab.agpr" not in loop,
        )
        expect(
            "accvgpr moves",
            k["totals"].get("accvgpr_write") == 1 and loop.get("accvgpr_read") == 1,
        )
        expect(
            "accvgpr moves stay in valu",
            k["totals"].get("valu") == 2,
            str(k["totals"].get("valu")),
        )

        def run(rules):
            return golden.check_isa("k", "gfx942", k, rules, "tc")

        ok_rules = [
            {"where": "each_loop", "count": "matrix", "min": 2, "max": 2, "why": "w"},
            {"where": "loop[0]", "count": "accvgpr_*", "max": 1, "why": "w"},
            {"where": "kernel", "count": "lds.load.*", "min": 2, "why": "w"},
            {"where": "kernel", "mnemonic": "v_mfma_\\w+", "min": 2, "why": "w"},
            {"where": "each_loop", "match": "vmcnt\\(0\\)", "max": 1, "why": "w"},
            {
                "where": "kernel",
                "match": "buffer_load\\S* .* nt$",
                "min": 1,
                "why": "w",
            },
        ]
        f = run(ok_rules)
        expect("rules that hold pass", f == [], "; ".join(f))
        cases = [
            (
                "max on a loop",
                {"where": "each_loop", "count": "matrix", "max": 1, "why": "two MFMAs"},
                "ISA k on gfx942: loop[0] .LBB0_1: observed 2, rule each_loop count 'matrix' <= 1 (two MFMAs)",
            ),
            (
                "min on the kernel",
                {"where": "kernel", "count": "scratch_ops", "min": 2, "why": "w"},
                "observed 1, rule kernel count 'scratch_ops' >= 2",
            ),
            (
                "glob of counters",
                {"where": "each_loop", "count": "accvgpr_*", "max": 0, "why": "w"},
                "observed 1, rule each_loop count 'accvgpr_*' <= 0",
            ),
            (
                "mnemonic regex",
                {"where": "each_loop", "mnemonic": "ds_read_b32", "max": 0, "why": "w"},
                "observed 1, rule each_loop mnemonic 'ds_read_b32' <= 0",
            ),
            (
                "text regex",
                {
                    "where": "each_loop",
                    "match": "s_waitcnt .*vmcnt\\(0\\)",
                    "max": 0,
                    "why": "w",
                },
                "observed 1, rule each_loop match",
            ),
            (
                "loop index past the loops",
                {"where": "loop[1]", "count": "matrix", "min": 1, "why": "w"},
                "the ISA has 1 innermost loop(s), none to check",
            ),
            (
                "matrix dst in VGPRs",
                {
                    "where": "each_loop",
                    "count": "matrix.dst.vgpr",
                    "max": 0,
                    "why": "w",
                },
                "observed 1, rule each_loop count 'matrix.dst.vgpr' <= 0",
            ),
        ]
        for name, rule, want in cases:
            f = run([rule])
            expect(
                "planted violation fails: " + name,
                len(f) == 1 and want in f[0] and "[toolchain tc]" in f[0],
                "; ".join(f) or "no failure",
            )
        s2 = os.path.join(tmp, "flat.s")
        open(s2, "w", newline="\n").write("f:\n\tv_add_f32 v0, v1, v2\n\ts_endpgm\n")
        f = golden.check_isa(
            "f",
            "gfx942",
            isa_stats.parse(s2, text=True)["f"],
            [{"where": "each_loop", "count": "matrix", "min": 1, "why": "w"}],
            "tc",
        )
        expect(
            "each_loop without a loop fails",
            len(f) == 1 and "0 innermost loop(s)" in f[0],
            "; ".join(f),
        )
        # Test-file validation
        bads = [
            ({"where": "kernel", "count": "matrix", "max": 1}, "needs a non-empty why"),
            (
                {
                    "where": "kernel",
                    "count": "matrix",
                    "mnemonic": "x",
                    "max": 1,
                    "why": "w",
                },
                "exactly one of",
            ),
            (
                {"where": "loops", "count": "matrix", "max": 1, "why": "w"},
                "where must be",
            ),
            (
                {"where": "kernel", "count": "matrix", "why": "w"},
                "needs min and/or max",
            ),
            (
                {"where": "kernel", "match": "(", "max": 1, "why": "w"},
                "not a regular expression",
            ),
            (
                {"where": "kernel", "count": "matrix", "max": -1, "why": "w"},
                "non-negative integer",
            ),
            (
                {
                    "where": "kernel",
                    "count": "matrix",
                    "max": 1,
                    "why": "w",
                    "extra": 1,
                },
                "unknown fields",
            ),
        ]
        for rule, want in bads:
            e = kernel_policy.check_isa_rule("t", rule)
            expect(
                "malformed rule refused: " + want,
                any(want in x for x in e),
                "; ".join(e) or "accepted",
            )

        # SGPR cap guard (golden.check_sgpr_growth): lane spills and loop lane reads of a kernel near the cap may
        # not grow over the recorded statistics; far from the cap, or with no growth, nothing fails.
        def entry(sgpr, lanes, loops, recorded=True):
            totals = {"instructions": 100}
            if recorded:
                totals["readlane"] = sum(loops)
            return {
                "resources": {"sgpr": sgpr, "sgpr_spill_lanes": lanes},
                "totals": totals,
                "loops": [{"readlane": r} if r else {} for r in loops],
            }

        cap, m = golden.SGPR_CAP, golden.SGPR_CAP_MARGIN

        def growth(old, new, margin=m):
            return golden.check_sgpr_growth("k", "gfx950", old, new, margin, "tc")

        g = growth(entry(cap, 58, [0, 1]), entry(cap, 69, [0, 9]))
        expect(
            "near the cap: lane spill and loop lane-read growth fail",
            len(g) == 2
            and "SGPR lane spills grew 58 -> 69" in g[0]
            and "loop[1] lane reads (v_readlane_b32) grew 1 -> 9" in g[1]
            and "SGPR k on gfx950" in g[0],
            "; ".join(g),
        )
        expect(
            "near the cap: no growth passes",
            growth(entry(cap, 58, [0, 1]), entry(cap, 57, [0, 1])) == [],
        )
        expect(
            "within the margin counts as near the cap (old or new)",
            len(growth(entry(cap - m, 0, [0]), entry(cap - m - 4, 2, [0]))) == 1
            and len(growth(entry(cap - m - 4, 0, [0]), entry(cap - m, 2, [0]))) == 1,
        )
        expect(
            "far from the cap: growth is the change report's, not a failure",
            growth(entry(cap - m - 1, 0, [0]), entry(cap - m - 1, 3, [4])) == [],
        )
        expect(
            "a wider margin reaches further",
            len(growth(entry(cap - 20, 0, [0]), entry(cap - 20, 3, [0]), margin=20))
            == 1,
        )
        g = growth(entry(cap, 4, [1, 2]), entry(cap, 4, [3]))
        expect(
            "different loop counts compare the loops' maximum",
            len(g) == 1 and "loop[max] lane reads (v_readlane_b32) grew 2 -> 3" in g[0],
            "; ".join(g),
        )
        expect(
            "a golden recorded before the lane-read statistic checks lane spills only",
            growth(entry(cap, 4, [1], recorded=False), entry(cap, 4, [5])) == []
            and len(growth(entry(cap, 4, [1], recorded=False), entry(cap, 5, [5])))
            == 1,
        )
        lst = os.path.join(tmp, "lanes.s")
        open(lst, "w", newline="\n").write(
            "k:\n\tv_writelane_b32 v1, s4, 0\n.LBB0_1:                                ; =>This Inner Loop Header: "
            "Depth=1\n\tv_readlane_b32 s4, v1, 0\n\ts_cbranch_scc1 .LBB0_1\n\ts_endpgm\n"
        )
        st = isa_stats.parse(lst)["k"]
        expect(
            "isa_stats counts lane reads and writes (kernel and loop)",
            st["totals"].get("readlane") == 1
            and st["totals"].get("writelane") == 1
            and st["inner_loops"][0]["counts"].get("readlane") == 1
            and golden.COUNT_KEYS.match("readlane")
            and golden.COUNT_KEYS.match("writelane"),
            json.dumps(st["totals"]),
        )

        # Mutations end to end (golden.py on a copy of gemm_blocks, gfx942)
        tree = os.path.join(tmp, "tree")
        shutil.copytree(
            os.path.join(B, "tests", "kernels", "gemm_blocks"),
            os.path.join(tree, "gemm_blocks"),
        )
        tf = os.path.join(tree, "gemm_blocks", "gemm_blocks.test.json")
        desc = os.path.join(tree, "gemm_blocks", "gemm_blocks.jitkcd.json")

        def golden_check():
            p = subprocess.run(
                [
                    sys.executable,
                    os.path.join(B, "tools", "golden.py"),
                    "budgets",
                    build,
                    tree,
                    "--targets",
                    "gfx942",
                    "--kernels",
                    "gemm_blocks",
                ],
                capture_output=True,
                text=True,
            )
            return p.returncode, p.stdout + p.stderr

        rc, out = golden_check()
        expect("gemm_blocks meets its rules on gfx942", rc == 0, out[-400:])
        real = json.load(open(tf))
        planted = dict(
            real,
            isa=real["isa"]
            + [
                {
                    "target": "gfx942",
                    "where": "each_loop",
                    "count": "matrix",
                    "max": 3,
                    "why": "planted",
                }
            ],
        )
        json.dump(planted, open(tf, "w", newline="\n"))
        rc, out = golden_check()
        expect(
            "a planted rule the ISA breaks fails the check",
            rc == 1
            and "ISA gemm_blocks on gfx942: loop[0]" in out
            and "observed 4, rule each_loop count 'matrix' <= 3 (planted)" in out,
            out[-400:],
        )
        json.dump(real, open(tf, "w", newline="\n"))
        d = json.load(open(desc))
        for kn in d["knobs"]:
            if kn["name"] == "bk":
                kn["default"] = 16
        json.dump(d, open(desc, "w", newline="\n"))
        rc, out = golden_check()
        # bk 16 leaves one MFMA K step per tile: the K loop is no longer the loop the rules describe
        expect(
            "a planted kernel change (bk 32 -> 16) fails the real rules",
            rc == 1
            and "ISA gemm_blocks on gfx942:" in out
            and "count 'matrix' >= 4" in out,
            out[-600:],
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_isa_rules: %s" % ("FAILED (%d)" % bad if bad else "ALL PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
