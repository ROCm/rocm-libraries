#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Differential test of jkl against the Lua 5.4.7 oracle through jkl_mock_front (no GPU, no LLVM).

jkl_mock_front runs a kernel's code as jitkc's front end does, with recording stand-ins for the IR builder; built
against jkl and against the vendored Lua (JKL_MOCK_ORACLE), the two must print identical traces: every builder
call and device-value operation with its arguments and source location, print() output, and the error with its
traceback. Covers every kernel source and std module the descriptors in the tree reach, on every target, with the
descriptor defaults and knob vectors from a gate corpus (tools/frontend_gate.py corpus), plus the regression
cases and the scripts in tests/jkl/cases/.

  differential.py MOCK_JKL MOCK_ORACLE [--corpus corpus.jsonl] [--per-desc N] [-j N] [--show N]
  differential.py MOCK_JKL --expected tests/jkl/cases/semantics.expected      # the cases against stored outputs
  differential.py MOCK_JKL MOCK_ORACLE --cases-only --write-expected FILE     # store the oracle's outputs

The stored outputs (semantics.expected, written from the oracle) keep the cases checkable without Lua in the tree.
"""
import argparse
import concurrent.futures as cf
import difflib
import json
import os
import random
import re
import subprocess
import sys
import shutil
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# Not searched for descriptors: build trees, vendored code, module bundles, caches.
SKIP_DIRS = ("third_party", "jitkc_modules", "__pycache__")


def target_facts():
    text = open(os.path.join(ROOT, "src", "desc", "descriptor.cpp")).read()
    out = {}
    for m in re.finditer(r"\{\.name=\"(gfx[^\"]+)\",([^}]*)\}", text):
        f = dict(re.findall(r"\.(\w+)=\s*(\"[^\"]*\"|[^,]+)", m.group(2)))
        g = lambda k: f[k].strip().strip('"')
        out[m.group(1)] = {
            "name": m.group(1),
            "wave_size": g("waveSize"),
            "lds_bytes": g("ldsBytes"),
            "is_rdna": g("isRdna"),
            "is_cdna": g("isCdna"),
            "has_wmma": g("hasWmma"),
            "has_mfma": g("hasMfma"),
            "gfx_major": g("gfxMajor"),
            "buffer_rsrc_word3": str(int(g("bufferRsrcWord3"), 16)),
            "wmma_layout": g("wmmaLayout"),
        }
    return out


def descriptors():
    """Every descriptor under the jitkc root (the kernel trees included), outside build trees and vendored code."""
    out = []
    for dp, dirs, fs in os.walk(ROOT):
        dirs[:] = [
            d for d in dirs if not (d.startswith((".", "build")) or d in SKIP_DIRS)
        ]
        out += [os.path.join(dp, f) for f in fs if f.endswith(".jitkcd.json")]
    return sorted(out)


def case_args(desc_path, desc, knobs, facts):
    d = os.path.dirname(desc_path)
    args = [
        os.path.join(d, desc.get("kernel", desc.get("name", "") + ".jitkc")),
        "--std",
        os.path.join(ROOT, "std"),
    ]
    for mp in desc.get("module_paths", []):
        args += ["--root", os.path.normpath(os.path.join(d, mp))]
    for p in desc.get("params", []):
        args += ["--param", p["name"]]
    vals = {k["name"]: k.get("default") for k in desc.get("knobs", [])}
    vals.update(knobs or {})
    for k, v in sorted(vals.items()):
        if isinstance(v, bool):
            v = "true" if v else "false"
        args += ["--knob", "%s=%s" % (k, v)]
    for k, v in facts.items():
        if v != "":
            args += ["--fact", "%s=%s" % (k, v)]
    return args


# Lua names a host function reachable under several names (jitkc's one pattern stub is string.find, match, gmatch
# and gsub) by whichever its seeded hash visits first, so the name varies from run to run; jkl names the first one.
ALIAS = re.compile(r"in function 'string\.(find|match|gmatch|gsub)'")


def normalize(text):
    return ALIAS.sub("in function 'string.<pattern function>'", text)


def run(exe, args):
    try:
        p = subprocess.run([exe] + args, capture_output=True, timeout=600)
        return p.stdout.decode("utf-8", "replace") + (
            ""
            if p.returncode == 0
            else "EXIT %d\n%s" % (p.returncode, p.stderr.decode()[-500:])
        )
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def main():
    tmp = tempfile.mkdtemp(prefix="jkl-diff-")
    try:
        return compare(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def compare(tmp):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("jkl")
    ap.add_argument("oracle", nargs="?")
    ap.add_argument(
        "--expected",
        help="compare the cases with these stored outputs instead of an oracle",
    )
    ap.add_argument(
        "--write-expected", help="write the oracle's outputs of the cases to this file"
    )
    ap.add_argument("--corpus")
    ap.add_argument("--per-desc", type=int, default=40)
    ap.add_argument("-j", type=int, default=2)
    ap.add_argument("--show", type=int, default=3)
    ap.add_argument("--only", help="regex on the descriptor path")
    ap.add_argument("--cases-only", action="store_true", help="only tests/jkl/cases")
    a = ap.parse_args()
    facts = target_facts()
    cases = []
    vectors = {}
    if a.corpus:
        for l in open(a.corpus):
            e = json.loads(l)
            if e["kind"] in ("enum", "sample", "catalog") and e["target"] in facts:
                vectors.setdefault(os.path.join(ROOT, e["desc"]), []).append(
                    (e["target"], e["knobs"])
                )
    for dp in descriptors():
        if a.cases_only or (a.only and not re.search(a.only, dp)):
            continue
        desc = json.load(open(dp))
        for t in sorted(facts):
            cases.append(
                (os.path.relpath(dp, ROOT), t, {}, case_args(dp, desc, {}, facts[t]))
            )
        vs = vectors.get(dp, [])
        rng = random.Random(dp)
        for t, kv in rng.sample(vs, min(len(vs), a.per_desc)):
            cases.append(
                (os.path.relpath(dp, ROOT), t, kv, case_args(dp, desc, kv, facts[t]))
            )
    # scripts: *.lua, and *.cases files of snippets ("-- @@ name" starts one)
    cdir = os.path.join(HERE, "cases")
    if os.path.isdir(cdir) and (not a.only or a.cases_only):
        for f in sorted(os.listdir(cdir)):
            if f.endswith(".lua"):
                cases.append(
                    (
                        "cases/" + f,
                        "-",
                        {},
                        [os.path.join(cdir, f), "--std", os.path.join(ROOT, "std")],
                    )
                )
            if f.endswith(".cases"):
                name, body = None, []
                for line in open(os.path.join(cdir, f)).read().split("\n") + ["-- @@ "]:
                    if line.startswith("-- @@ "):
                        if name:
                            sp = os.path.join(tmp, name + ".lua")
                            open(sp, "w").write("\n".join(body) + "\n")
                            cases.append(
                                (
                                    "cases/" + name,
                                    "-",
                                    {},
                                    [sp, "--std", os.path.join(ROOT, "std")],
                                )
                            )
                        name, body = line[6:].strip(), []
                    elif name:
                        body.append(line)
    if a.cases_only:
        cases = [c for c in cases if c[0].startswith("cases/")]
    # regression cases
    rdir = os.path.join(ROOT, "tests", "robust", "regressions")
    if not a.only and not a.cases_only:
        for f in sorted(os.listdir(rdir)):
            c = json.load(open(os.path.join(rdir, f)))
            if not (c.get("desc") and c.get("kernel")):
                continue
            try:
                desc = json.loads(c["desc"])
            except ValueError:
                continue
            kname = (
                desc.get("kernel") if isinstance(desc.get("kernel"), str) else "k.jitkc"
            )
            kname = os.path.basename(kname) or "k.jitkc"
            d = os.path.join(tmp, f[:-5])
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, kname), "w").write(c["kernel"])
            desc["kernel"] = kname
            json.dump(desc, open(os.path.join(d, "d.jitkcd.json"), "w"))
            t = c["target"].split(":")[0] if c.get("target") else "gfx1151"
            cases.append(
                (
                    "regressions/" + f,
                    t,
                    c.get("knobs") or {},
                    case_args(
                        os.path.join(d, "d.jitkcd.json"),
                        desc,
                        c.get("knobs") if isinstance(c.get("knobs"), dict) else {},
                        facts.get(t, facts["gfx1151"]),
                    ),
                )
            )

    stored = None
    if a.expected:
        stored = json.load(open(a.expected))
        cases = [c for c in cases if c[0].startswith("cases/")]
        missing = sorted(set(c[0] for c in cases) - set(stored))
        if missing:
            print("no stored output for: " + ", ".join(missing))
            return 1

    def one(c):
        if a.write_expected:
            return c, "", run(a.oracle, c[3])
        ref = stored[c[0]] if stored is not None else run(a.oracle, c[3])
        return c, normalize(run(a.jkl, c[3])), normalize(ref)

    if a.write_expected:
        with cf.ThreadPoolExecutor(a.j) as ex:
            out = {
                c[0]: oo for c, _, oo in ex.map(one, cases) if c[0].startswith("cases/")
            }
        with open(a.write_expected, "w") as fo:
            json.dump(out, fo, indent=0, sort_keys=True)
            fo.write("\n")
        print("wrote %d outputs to %s" % (len(out), a.write_expected))
        return 0
    diffs = []
    same = 0
    with cf.ThreadPoolExecutor(a.j) as ex:
        for c, oj, oo in ex.map(one, cases):
            if oj == oo:
                same += 1
            else:
                diffs.append((c, oj, oo))
    by = {}
    for c, _, _ in diffs:
        by[c[0]] = by.get(c[0], 0) + 1
    print(
        "differential: %d cases, %d identical, %d differ"
        % (len(cases), same, len(diffs))
    )
    for k, n in sorted(by.items(), key=lambda x: -x[1]):
        print("  differ: %4d  %s" % (n, k))
    for c, oj, oo in diffs[: a.show]:
        print("\n=== %s %s %s" % (c[0], c[1], json.dumps(c[2])))
        print("args:", " ".join(c[3]))
        d = list(
            difflib.unified_diff(
                oo.split("\n"), oj.split("\n"), "oracle", "jkl", lineterm="", n=2
            )
        )
        print("\n".join(d[:40]))
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
