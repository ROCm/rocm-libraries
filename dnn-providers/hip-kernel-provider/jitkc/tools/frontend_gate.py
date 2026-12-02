#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Front-end identity gate: two jitkc builds that differ only in the front end (JITKC_FRONTEND=lua and
JITKC_FRONTEND=jkl) must turn every kernel source in the tree into the same output. No GPU.

  frontend_gate.py corpus BUILD OUT_DIR [--per-target N] [--sample N] [--seed S] [--cases DIR]...
  frontend_gate.py bir    BUILD OUT_DIR RUN [-j N]
  frontend_gate.py co     BUILD OUT_DIR RUN [-j N] [--per-target N]
  frontend_gate.py diff   OUT_DIR RUN_A RUN_B [--kind bir|co] [--show N] [--build-a B --build-b B]

BUILD is a jitkc build directory (it holds `jitkc` and `jitkc-worker`). OUT_DIR holds the corpus and one directory per
run; RUN names a run (e.g. lua, lua2, jkl).

- corpus: every descriptor under the jitkc root (the kernel trees, tests, examples, KB probes; not build trees or
  third_party), on every target in the target table, with: the descriptor defaults; every valid knob vector
  (`jitkc enumerate`) when the knob space has at most --enum-max vectors, else --sample seeded random vectors from the knob domains (invalid ones are part of the corpus:
  their diagnostics compare too); a fusion request beside the descriptor (*.fusion.json), on the defaults; every
  catalog vector (the descriptor's "catalog" file, per arch). Plus the cases under tests/robust/regressions (and any
  --cases DIR in that format), materialized under OUT_DIR/cases/. Writes OUT_DIR/corpus.jsonl.
- bir (Gate A): `jitkc bir --batch --emit bir --locations` per descriptor x target x fusion group: the BIR text with
  every op's source location, exact float constants and artifact notes, or the diagnostic of a failing variant.
  Writes OUT_DIR/RUN/bir.jsonl (sha256 of each output; the full text of diagnostics) and the stderr of each group
  (print() output, with addresses masked).
- co (Gate B): `jitkc compile` of a subset: per descriptor x target, the defaults, catalog vectors, fusion cases,
  regression cases and up to --per-target more vectors that the bir run of RUN found valid (a seeded sample). Records
  the content key and the sha256 of the code object and of the launch metadata. Needs the bir run of RUN first.
- diff: compares two runs record by record; with --build-a/--build-b it re-runs the first --show differing variants
  and prints a unified diff of their text.

Exit status of diff: 0 = identical, 1 = differences.
"""
import argparse
import concurrent.futures as cf
import difflib
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Not searched for descriptors: build trees, vendored code, module bundles, caches.
SKIP_DIRS = ("third_party", "jitkc_modules", "__pycache__")
ADDR = re.compile(r"0x[0-9a-fA-F]{6,}")
PID = re.compile(r"\b(worker|pid) [0-9]+")


def targets():
    """Every target in the compiler's target table (src/desc/descriptor.cpp)."""
    text = open(os.path.join(ROOT, "src", "desc", "descriptor.cpp")).read()
    names = re.findall(r'\{\s*\.name\s*=\s*"(gfx[0-9a-z-]+)"', text)
    if not names:
        sys.exit("frontend_gate: no targets found in src/desc/descriptor.cpp")
    return names


def run(cmd, stdin=None, timeout=None):
    p = subprocess.run(
        cmd, input=stdin, capture_output=True, text=True, timeout=timeout
    )
    return p.returncode, p.stdout, p.stderr


def jitkc_bin(build):
    return os.path.join(os.path.abspath(build), "jitkc")


def descriptors():
    """Every descriptor under the jitkc root (the kernel trees included), outside build trees and vendored code."""
    out = []
    for dp, dirs, fs in os.walk(ROOT):
        dirs[:] = [
            d for d in dirs if not (d.startswith((".", "build")) or d in SKIP_DIRS)
        ]
        for f in fs:
            if f.endswith(".jitkcd.json"):
                out.append(os.path.relpath(os.path.join(dp, f), ROOT))
    return sorted(out)


def sha(text):
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def mask(text):
    """Addresses and process ids differ between runs."""
    return PID.sub(r"\1 ?", ADDR.sub("0x?", text))


# ---------------------------------------------------------------- corpus


def cmd_corpus(a):
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    jk = jitkc_bin(a.build)
    tgts = targets()
    entries = []
    stats = {}

    def add(desc, target, knobs, kind, fusion=None, case=None):
        entries.append(
            {
                "id": "%06d" % len(entries),
                "desc": desc,
                "target": target,
                "knobs": knobs,
                "fusion": fusion,
                "kind": kind,
                "case": case,
            }
        )

    for d in descriptors():
        rc, so, se = run([jk, "schema", os.path.join(ROOT, d)])
        if rc != 0:
            print("schema failed: %s: %s" % (d, (so + se)[:300]))
            continue
        schema = json.loads(so)
        dims = [(k["name"], k.get("values") or []) for k in schema.get("knobs", [])]
        space = 1
        for _, v in dims:
            space *= max(len(v), 1)
        desc_json = json.load(open(os.path.join(ROOT, d)))
        fusions = sorted(
            os.path.relpath(
                os.path.join(os.path.dirname(os.path.join(ROOT, d)), f), ROOT
            )
            for f in os.listdir(os.path.dirname(os.path.join(ROOT, d)))
            if f.endswith(".fusion.json")
        )
        catalog = {}
        if isinstance(desc_json.get("catalog"), str):
            cpath = os.path.join(
                os.path.dirname(os.path.join(ROOT, d)), desc_json["catalog"]
            )
            if os.path.exists(cpath):
                for arch, vs in json.load(open(cpath)).get("archs", {}).items():
                    catalog[arch] = [v["knobs"] for v in vs]
        n0 = len(entries)
        for t in tgts:
            add(d, t, {}, "default")
            for f in fusions:
                add(d, t, {}, "fusion", fusion=f)
            for kv in catalog.get(t, []):
                add(d, t, kv, "catalog")
            if space <= a.enum_max:
                rc, so, se = run(
                    [
                        jk,
                        "enumerate",
                        os.path.join(ROOT, d),
                        "--target",
                        t,
                        "--limit",
                        str(a.enum_max),
                    ]
                )
                vs = json.loads(so).get("variants", []) if rc == 0 else []
                rng = random.Random("%s|%s|%d" % (d, t, a.seed))
                if len(vs) > a.per_target:
                    vs = rng.sample(vs, a.per_target)
                for kv in vs:
                    add(d, t, kv, "enum")
            else:
                rng = random.Random("%s|%s|%d" % (d, t, a.seed))
                seen = set()
                for _ in range(a.sample):
                    kv = {n: rng.choice(v) for n, v in dims if v}
                    s = json.dumps(kv, sort_keys=True)
                    if s not in seen:
                        seen.add(s)
                        add(d, t, kv, "sample")
        stats[d] = {"space": space, "entries": len(entries) - n0}
        print(
            "%-70s space %-14d entries %d" % (d, space, len(entries) - n0), flush=True
        )

    # Regression cases (tests/robust/regressions format): a descriptor and kernel text, target, knobs, fusion.
    case_dirs = [os.path.join(ROOT, "tests", "robust", "regressions")] + list(
        a.cases or []
    )
    ncases = 0
    for cd in case_dirs:
        for f in sorted(os.listdir(cd)):
            if not f.endswith(".json"):
                continue
            c = json.load(open(os.path.join(cd, f)))
            if not (c.get("desc") and c.get("kernel") and c.get("target")):
                continue
            name = os.path.splitext(f)[0]
            cdir = os.path.join(
                out, "cases", os.path.basename(os.path.normpath(cd)), name
            )
            os.makedirs(cdir, exist_ok=True)
            try:
                kname = json.loads(c["desc"]).get("kernel") or "kernel.jitkc"
            except (ValueError, AttributeError):
                kname = "kernel.jitkc"
            if not isinstance(kname, str) or "/" in kname or kname in ("", ".", ".."):
                kname = "kernel.jitkc"
            dpath = os.path.join(cdir, "case.jitkcd.json")
            open(dpath, "w").write(c["desc"])
            open(os.path.join(cdir, kname), "w").write(c["kernel"])
            fus = None
            if c.get("fusion"):
                fus = os.path.join(cdir, "case.fusion.json")
                open(fus, "w").write(c["fusion"])
            knobs = c.get("knobs") or {}
            if isinstance(knobs, str):
                try:
                    knobs = json.loads(knobs)
                except ValueError:
                    knobs = {}
            add(dpath, c["target"], knobs, "case", fusion=fus, case=name)
            ncases += 1
    with open(os.path.join(out, "corpus.jsonl"), "w") as fo:
        for e in entries:
            fo.write(json.dumps(e, sort_keys=True) + "\n")
    json.dump(
        {
            "targets": tgts,
            "descriptors": stats,
            "cases": ncases,
            "entries": len(entries),
            "seed": a.seed,
        },
        open(os.path.join(out, "corpus-stats.json"), "w"),
        indent=1,
        sort_keys=True,
    )
    print(
        "corpus: %d entries (%d descriptors x %d targets, %d cases)"
        % (len(entries), len(stats), len(tgts), ncases)
    )


def load_corpus(out):
    return [json.loads(l) for l in open(os.path.join(out, "corpus.jsonl"))]


def abspath_of(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


# ---------------------------------------------------------------- bir (Gate A)


def bir_group(jk, group, entries, timeout):
    desc, target, fusion = group
    cmd = [
        jk,
        "bir",
        abspath_of(desc),
        "--target",
        target,
        "--batch",
        "--emit",
        "bir",
        "--locations",
    ]
    if fusion:
        cmd += ["--fusion", abspath_of(fusion)]
    stdin = "".join(json.dumps(e["knobs"], sort_keys=True) + "\n" for e in entries)
    t0 = time.time()
    try:
        rc, so, se = run(cmd, stdin=stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        return (
            [
                {"id": e["id"], "status": "TIMEOUT", "sha": "", "text": ""}
                for e in entries
            ],
            "",
            time.time() - t0,
        )
    recs = []
    lines = so.split("\n")
    i = 0
    for e in entries:
        if i >= len(lines) or not lines[i]:
            recs.append(
                {
                    "id": e["id"],
                    "status": "MISSING rc=%d" % rc,
                    "sha": "",
                    "text": mask(se[-2000:]),
                }
            )
            continue
        head = lines[i]
        i += 1
        body = []
        while i < len(lines) and lines[i] != "@@END":
            body.append(lines[i])
            i += 1
        i += 1
        text = "\n".join(body)
        if head.startswith("FAIL"):
            t = mask(text)
            recs.append({"id": e["id"], "status": head, "sha": sha(t), "text": t})
        else:
            recs.append({"id": e["id"], "status": "OK", "sha": sha(text), "text": ""})
    return recs, mask(se), time.time() - t0


def cmd_bir(a):
    out = os.path.abspath(a.out)
    rd = os.path.join(out, a.run)
    os.makedirs(rd, exist_ok=True)
    jk = jitkc_bin(a.build)
    corpus = load_corpus(out)
    groups = {}
    for e in corpus:
        groups.setdefault((e["desc"], e["target"], e["fusion"] or ""), []).append(e)
    done = {}
    resfile = os.path.join(rd, "bir.jsonl")
    if os.path.exists(resfile):
        for l in open(resfile):
            r = json.loads(l)
            done[r["id"]] = r
    todo = [(g, es) for g, es in groups.items() if not all(e["id"] in done for e in es)]
    print(
        "bir %s: %d groups (%d to run), %d entries"
        % (a.run, len(groups), len(todo), len(corpus)),
        flush=True,
    )
    t0 = time.time()
    with open(resfile, "a") as fo, open(
        os.path.join(rd, "bir-stderr.jsonl"), "a"
    ) as fe, open(
        os.path.join(rd, "bir-times.jsonl"), "a"
    ) as ft, cf.ThreadPoolExecutor(
        a.j
    ) as ex:
        futs = {ex.submit(bir_group, jk, g, es, a.timeout): (g, es) for g, es in todo}
        for n, f in enumerate(cf.as_completed(futs)):
            g, es = futs[f]
            recs, err, secs = f.result()
            for r in recs:
                fo.write(json.dumps(r, sort_keys=True) + "\n")
            fe.write(json.dumps({"group": list(g), "stderr": err}) + "\n")
            ft.write(
                json.dumps({"group": list(g), "n": len(es), "seconds": round(secs, 3)})
                + "\n"
            )
            fo.flush()
            if n % 200 == 0:
                print(
                    "  %d/%d groups, %.0f s" % (n, len(todo), time.time() - t0),
                    flush=True,
                )
    summarize(rd, "bir")


# ---------------------------------------------------------------- co (Gate B)


def co_one(jk, e, tmp, timeout):
    o = os.path.join(tmp, e["id"])
    cmd = [
        jk,
        "compile",
        abspath_of(e["desc"]),
        "--target",
        e["target"],
        "--knobs",
        json.dumps(e["knobs"]),
        "-o",
        o,
    ]
    if e["fusion"]:
        cmd += ["--fusion", abspath_of(e["fusion"])]
    try:
        rc, so, se = run(cmd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"id": e["id"], "status": "TIMEOUT"}
    try:
        j = json.loads(so)
    except ValueError:
        return {
            "id": e["id"],
            "status": "BADJSON rc=%d" % rc,
            "text": mask((so + se)[-2000:]),
        }
    r = {"id": e["id"]}
    if j.get("ok"):
        r["status"] = "OK"
        r["key"] = j.get("key")
        for ext in ("co", "json"):
            p = o + "." + ext
            r[ext] = (
                hashlib.sha256(open(p, "rb").read()).hexdigest()
                if os.path.exists(p)
                else ""
            )
            if os.path.exists(p):
                os.unlink(p)
    else:
        r["status"] = "FAIL %s %s" % (j.get("stage"), j.get("status"))
        r["text"] = mask(j.get("diagnostic", ""))
    return r


def co_select(out, run_name, per_target, seed):
    corpus = load_corpus(out)
    bir = {}
    for l in open(os.path.join(out, run_name, "bir.jsonl")):
        r = json.loads(l)
        bir[r["id"]] = r
    sel = []
    pool = {}
    for e in corpus:
        if e["kind"] in ("default", "fusion", "catalog", "case"):
            sel.append(e)
        elif bir.get(e["id"], {}).get("status") == "OK":
            pool.setdefault((e["desc"], e["target"]), []).append(e)
    for key in sorted(pool):
        es = pool[key]
        rng = random.Random("%s|%s|co|%d" % (key[0], key[1], seed))
        sel += es if len(es) <= per_target else rng.sample(es, per_target)
    return sorted(sel, key=lambda e: e["id"])


def cmd_co(a):
    out = os.path.abspath(a.out)
    rd = os.path.join(out, a.run)
    os.makedirs(rd, exist_ok=True)
    jk = jitkc_bin(a.build)
    selfile = os.path.join(out, "co-select.jsonl")
    if not os.path.exists(selfile):
        sel = co_select(out, a.select_from or a.run, a.per_target, a.seed)
        with open(selfile, "w") as fo:
            for e in sel:
                fo.write(json.dumps(e, sort_keys=True) + "\n")
    sel = [json.loads(l) for l in open(selfile)]
    resfile = os.path.join(rd, "co.jsonl")
    done = set()
    if os.path.exists(resfile):
        done = {json.loads(l)["id"] for l in open(resfile)}
    todo = [e for e in sel if e["id"] not in done]
    print(
        "co %s: %d selected, %d to compile" % (a.run, len(sel), len(todo)), flush=True
    )
    tmp = tempfile.mkdtemp(prefix="jitkc-gate-co-")
    t0 = time.time()
    with open(resfile, "a") as fo, cf.ThreadPoolExecutor(a.j) as ex:
        futs = [ex.submit(co_one, jk, e, tmp, a.timeout) for e in todo]
        for n, f in enumerate(cf.as_completed(futs)):
            fo.write(json.dumps(f.result(), sort_keys=True) + "\n")
            fo.flush()
            if n % 500 == 0:
                print("  %d/%d, %.0f s" % (n, len(todo), time.time() - t0), flush=True)
    summarize(rd, "co")


def summarize(rd, kind):
    recs = [json.loads(l) for l in open(os.path.join(rd, kind + ".jsonl"))]
    by = {}
    for r in recs:
        s = r["status"].split(" ")[0]
        by[s] = by.get(s, 0) + 1
    print(
        "%s %s: %d records %s"
        % (os.path.basename(rd), kind, len(recs), json.dumps(by, sort_keys=True))
    )


# ---------------------------------------------------------------- diff


def cmd_diff(a):
    out = os.path.abspath(a.out)
    corpus = {e["id"]: e for e in load_corpus(out)}
    if a.kind == "co":
        sel = os.path.join(out, "co-select.jsonl")
        corpus.update({json.loads(l)["id"]: json.loads(l) for l in open(sel)})

    def load(run_name):
        m = {}
        for l in open(os.path.join(out, run_name, a.kind + ".jsonl")):
            r = json.loads(l)
            m[r["id"]] = r
        return m

    A, B = load(a.run_a), load(a.run_b)
    fields = (
        ("status", "sha", "text")
        if a.kind == "bir"
        else ("status", "key", "co", "json", "text")
    )
    ids = sorted(set(A) | set(B))
    diffs, missing = [], []
    counts = {"same": 0, "ok": 0, "fail": 0}
    for i in ids:
        ra, rb = A.get(i), B.get(i)
        if ra is None or rb is None:
            missing.append(i)
            continue
        if all(ra.get(f) == rb.get(f) for f in fields):
            counts["same"] += 1
            counts["ok" if ra["status"] == "OK" else "fail"] += 1
        else:
            diffs.append(i)
    by_group = {}
    for i in diffs:
        e = corpus.get(i, {})
        k = "%s %s" % (e.get("desc"), e.get("kind"))
        by_group[k] = by_group.get(k, 0) + 1
    print(
        "%s %s vs %s: %d compared, %d identical (%d ok, %d diagnostics), %d differ, %d missing"
        % (
            a.kind,
            a.run_a,
            a.run_b,
            len(ids) - len(missing),
            counts["same"],
            counts["ok"],
            counts["fail"],
            len(diffs),
            len(missing),
        )
    )
    for k, n in sorted(by_group.items(), key=lambda x: -x[1]):
        print("  differ: %5d  %s" % (n, k))
    for i in diffs[: a.show]:
        e = corpus.get(i, {})
        ra, rb = A[i], B[i]
        print(
            "\n=== %s %s %s knobs=%s fusion=%s"
            % (
                i,
                e.get("desc"),
                e.get("target"),
                json.dumps(e.get("knobs")),
                e.get("fusion"),
            )
        )
        for f in fields:
            if ra.get(f) != rb.get(f) and f != "text":
                print("  %s: %s | %s" % (f, ra.get(f), rb.get(f)))
        ta, tb = ra.get("text", ""), rb.get("text", "")
        if a.build_a and a.build_b and a.kind == "bir":
            ta = rerun_bir(a.build_a, e)
            tb = rerun_bir(a.build_b, e)
        if ta != tb:
            d = list(
                difflib.unified_diff(
                    ta.split("\n"), tb.split("\n"), a.run_a, a.run_b, lineterm="", n=2
                )
            )
            print("\n".join(d[: a.lines]))
    return 1 if diffs or missing else 0


def rerun_bir(build, e):
    cmd = [
        jitkc_bin(build),
        "bir",
        abspath_of(e["desc"]),
        "--target",
        e["target"],
        "--knobs",
        json.dumps(e["knobs"]),
        "--locations",
    ]
    if e.get("fusion"):
        cmd += ["--fusion", abspath_of(e["fusion"])]
    rc, so, se = run(cmd)
    return mask(so)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("corpus")
    c.add_argument("build")
    c.add_argument("out")
    c.add_argument(
        "--enum-max",
        type=int,
        default=50000,
        help="enumerate knob spaces up to this size",
    )
    c.add_argument(
        "--per-target",
        type=int,
        default=600,
        help="enumerated vectors kept per descriptor x target",
    )
    c.add_argument(
        "--sample",
        type=int,
        default=600,
        help="random vectors per target for larger spaces",
    )
    c.add_argument("--seed", type=int, default=1)
    c.add_argument(
        "--cases", action="append", help="another directory of regression-format cases"
    )
    b = sp.add_parser("bir")
    b.add_argument("build")
    b.add_argument("out")
    b.add_argument("run")
    b.add_argument("-j", type=int, default=os.cpu_count())
    b.add_argument("--timeout", type=int, default=3600)
    o = sp.add_parser("co")
    o.add_argument("build")
    o.add_argument("out")
    o.add_argument("run")
    o.add_argument("-j", type=int, default=os.cpu_count())
    o.add_argument("--timeout", type=int, default=600)
    o.add_argument("--per-target", type=int, default=12)
    o.add_argument("--seed", type=int, default=1)
    o.add_argument(
        "--select-from",
        help="the run whose bir results choose the subset (default: RUN)",
    )
    d = sp.add_parser("diff")
    d.add_argument("out")
    d.add_argument("run_a")
    d.add_argument("run_b")
    d.add_argument("--kind", default="bir", choices=["bir", "co"])
    d.add_argument("--show", type=int, default=5)
    d.add_argument("--lines", type=int, default=60)
    d.add_argument("--build-a")
    d.add_argument("--build-b")
    a = p.parse_args()
    return {"corpus": cmd_corpus, "bir": cmd_bir, "co": cmd_co, "diff": cmd_diff}[
        a.cmd
    ](a) or 0


if __name__ == "__main__":
    sys.exit(main())
