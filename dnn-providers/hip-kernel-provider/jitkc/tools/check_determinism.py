#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Determinism and compile latency over a kernel tree (RFC 0023 A5, L1, L3). CPU only.

  check_determinism.py <build-or-prefix> <root>... [--targets gfx1151,gfx942] [--variants 3]

1. Builds a job list: every descriptor under the roots (recursively) with default knobs plus up to
   --variants single-knob variants that pass jitkcCheck, on each target where it compiles.
2. Compiles the list in four separate processes: two identical ones, one with another working
   directory, environment (HOME, TMPDIR, TZ, LANG/LC_ALL, PATH) and job order, and one more. Every job
   must give the same status, code-object bytes, key and metadata in all four.
3. Latency: process A times library load + context creation, the first compile (one-time init,
   L3), then every job cold (first time in the process) and warm (again, same process, no cache).

Fails, besides a difference: a job whose compile fails for any reason but a decline (JITKC_STATUS_UNSUPPORTED,
the generator's jitkc.require: jitkcCheck has already passed), even when it fails the same way in every
process; a descriptor jitkcCheck accepts on none of the targets at its default knobs, or whose default-knob
jobs all decline; no job compiled; and files left in the alternate working directory, HOME or TMPDIR.

<build-or-prefix> is a jitkc build directory or an install prefix. Any kernel tree can run it;
tests/robust/determinism.py runs it on jitkc's own test kernels and adds the key checks.
"""
import argparse
import ctypes
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
UNSUPPORTED = 3  # JITKC_STATUS_UNSUPPORTED: a decline, never a failure


def descriptors(roots):
    out = []
    for root in roots:
        for d, _, files in os.walk(root):
            out += [os.path.join(d, f) for f in files if f.endswith(".jitkcd.json")]
    return sorted(out)


def job_list(api, ctx, paths, targets, nvar, first=None):
    """[(label, desc_path, knobs_json, target)], `first` (a kernel name) at default knobs first (the L3 probe)."""
    import jitkc_ctypes as B

    jobs = []
    names = [json.load(open(p))["name"] for p in paths]
    for path in paths:
        st, k, msg = api.kernel_file(ctx, path)
        assert st == 0, msg
        schema = json.loads(api.lib.jitkcKernelSchemaJson(k).decode())
        # Several descriptors of one kernel (one per parameter list) are labelled by file as well.
        kname = schema["name"]
        if names.count(kname) > 1:
            kname += "[%s]" % os.path.basename(path)[: -len(".jitkcd.json")]
        variants = [{}]
        for kn in schema["knobs"]:
            alts = [v for v in kn["values"] if v != kn.get("default")]
            if alts and len(variants) <= nvar:
                variants.append({kn["name"]: alts[0]})
        for t in targets:
            for v in variants:
                _, knobs, _ = api.knobs(k, json.dumps(v))
                d = ctypes.c_void_p()
                ok = api.lib.jitkcCheck(k, knobs, t.encode(), ctypes.byref(d)) == 0
                api.take_diag(d)
                api.lib.jitkcKnobsDestroy(knobs)
                if ok:
                    label = "%s@%s%s" % (
                        kname,
                        t,
                        "" if not v else ":" + ",".join("%s=%s" % i for i in v.items()),
                    )
                    jobs.append((label, path, json.dumps(v), t))
        api.lib.jitkcKernelDestroy(k)
    jobs.sort(
        key=lambda j: (
            not (first and j[0].startswith(first + "@")) or ":" in j[0],
            j[0],
        )
    )
    return jobs


def child(build, jobs_file, out_file, reverse):
    """Compiles the jobs; writes per-job digests and timings."""
    t0 = time.perf_counter()
    import jitkc_ctypes as B

    api = B.Api(build)
    ctx = api.context()
    t_init = time.perf_counter() - t0
    jobs = json.load(open(jobs_file))
    order = list(reversed(jobs)) if reverse else jobs
    res, cold, warm = {}, {}, {}
    loaded = {}
    for pass_ in ("cold", "warm"):
        for label, path, knobs, target in order:
            if path not in loaded:
                st, k, msg = api.kernel_file(ctx, path)
                assert st == 0, msg
                loaded[path] = k
            _, kn, _ = api.knobs(loaded[path], knobs)
            api.lib.jitkcArtifactCacheClear()  # both passes compile (in the worker); the cache is checked apart
            t = time.perf_counter()
            st, a, msg = api.compile(ctx, loaded[path], kn, target)
            dt = time.perf_counter() - t
            (cold if pass_ == "cold" else warm)[label] = dt
            if st == 0:
                r = {
                    "status": 0,
                    "co": hashlib.sha256(api.code_object(a)).hexdigest(),
                    "key": api.key(a),
                    "md": hashlib.sha256(api.metadata(a).encode()).hexdigest(),
                }
                api.lib.jitkcArtifactDestroy(a)
            else:
                r = {"status": st, "diag": msg}
            api.lib.jitkcKnobsDestroy(kn)
            if pass_ == "cold":
                res[label] = r
            elif res[label] != r:
                res[label] = {
                    "status": -1,
                    "diag": "second compile in the same process differs",
                }
    json.dump(
        {
            "results": res,
            "cold": cold,
            "warm": warm,
            "init_s": t_init,
            "first": order[0][0],
        },
        open(out_file, "w", newline="\n"),
    )


def run_child(build, jobs_file, out_file, cwd, env, reverse):
    cmd = [
        sys.executable,
        "-I",
        os.path.abspath(__file__),
        build,
        "--child",
        jobs_file,
        out_file,
    ]
    if reverse:
        cmd.append("--reverse")
    subprocess.run(
        (["nice", "-n", "10"] if os.name != "nt" else []) + cmd,
        cwd=cwd,
        env=env,
        check=True,
    )
    return json.load(open(out_file))


def run(build, paths, targets, nvar, first=None, tag="jitkc-det-"):
    """Compiles every job in four processes; prints the result and latency. Returns (failures, api, ctx, tmp)."""
    import jitkc_ctypes as B

    api = B.Api(build)
    ctx = api.context()
    print("build id: %s" % api.lib.jitkcBuildId().decode())
    jobs = job_list(api, ctx, paths, targets, nvar, first)
    tmp = tempfile.mkdtemp(prefix=tag)
    jf = os.path.join(tmp, "jobs.json")
    json.dump(jobs, open(jf, "w", newline="\n"))
    print(
        "%d jobs (%d descriptors x targets %s x default + up to %d variants)"
        % (len(jobs), len(paths), ",".join(targets), nvar)
    )
    bad = 0
    # a descriptor with no default-knob job: jitkcCheck declines it on every target (a constraint or
    # target-fact regression would otherwise drop it from the run without a word)
    accepted = {path for label, path, knobs, t in jobs if knobs == "{}"}
    for path in paths:
        if path not in accepted:
            bad += 1
            print(
                "  FAIL %s: jitkcCheck accepts its default knobs on none of %s"
                % (path, ",".join(targets))
            )
    if not jobs:
        print("A5 determinism: no jobs: FAIL")
        return bad + 1, api, ctx, tmp

    env = dict(os.environ)
    alt_cwd = tempfile.mkdtemp(prefix="jitkc-det-cwd-")
    alt_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": alt_cwd,
        "TMPDIR": alt_cwd,
        "TZ": "Asia/Kolkata",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "12345",
    }
    # Where the library, the program and the worker are (a host build such as the hip kernel provider's
    # superbuild puts them outside the build directory) is not environment the compile may depend on.
    for k in ("JITKC_LIB", "JITKC_CLI", "JITKC_WORKER_PATH"):
        if os.environ.get(k):
            alt_env[k] = os.environ[k]
    home = os.getcwd()
    r1 = run_child(build, jf, os.path.join(tmp, "a.json"), home, env, False)
    r2 = run_child(build, jf, os.path.join(tmp, "b.json"), home, env, False)
    r3 = run_child(build, jf, os.path.join(tmp, "c.json"), alt_cwd, alt_env, True)
    # Process D: a fourth process (the code generator keeps no disk cache of its own; jitkc's
    # own cache is off in these jobs), so every compile is cold.
    r4 = run_child(build, jf, os.path.join(tmp, "d.json"), home, env, False)
    compiled = sum(1 for r in r1["results"].values() if r["status"] == 0)
    declined = sum(1 for r in r1["results"].values() if r["status"] == UNSUPPORTED)
    for label, path, knobs, t in jobs:
        r = r1["results"][label]
        if r["status"] not in (0, UNSUPPORTED, -1):
            bad += 1
            print("  FAILED %s: status %s: %s" % (label, r["status"], r.get("diag")))
    for path in paths:
        mine = [
            r1["results"][label]
            for label, p, knobs, t in jobs
            if p == path and knobs == "{}"
        ]
        if mine and all(r["status"] == UNSUPPORTED for r in mine):
            bad += 1
            print("  FAIL %s: every default-knob job declines" % path)
    for label in r1["results"]:
        x, y, z, w = (
            r1["results"][label],
            r2["results"][label],
            r3["results"][label],
            r4["results"][label],
        )
        if not (x == y == z == w) or x["status"] == -1:
            bad += 1
            print("  DIFFERS %s\n    A %s\n    B %s\n    C %s" % (label, x, y, z))
    if compiled == 0:
        bad += 1
        print("  FAIL: no job compiled")
    print(
        "A5 determinism: %d jobs (%d compiled, %d declined by the generator, %d failed) identical across 2 "
        "processes + 1 process with another cwd/env/job order + 1 more process: %s"
        % (
            len(jobs),
            compiled,
            declined,
            len(jobs) - compiled - declined,
            "PASS" if not bad else "FAIL (%d)" % bad,
        )
    )
    stray = [f for f in os.listdir(alt_cwd)]
    bad += bool(stray)
    print(
        "A8 no temp files: files left in the alternate cwd/HOME/TMPDIR: %s%s"
        % (stray or "none", ": FAIL" if stray else "")
    )
    if compiled:
        for t, r in (("A", r1), ("D", r4)):
            latency(t, r, targets)
    json.dump(
        {"a": r1, "b": r2, "c": r3, "d": r4},
        open(os.path.join(tmp, "all.json"), "w", newline="\n"),
    )
    return bad, api, ctx, tmp


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100.0 * (len(xs) - 1))))]


def latency(tag, r1, targets):
    cold = [v for k, v in r1["cold"].items() if k != r1["first"]]
    warm = list(r1["warm"].values())
    ok_labels = [k for k, r in r1["results"].items() if r["status"] == 0]
    cold_ok = [r1["cold"][k] for k in ok_labels if k != r1["first"]]
    warm_ok = [r1["warm"][k] for k in ok_labels]
    first = r1["cold"][r1["first"]]
    first_again = r1["warm"][r1["first"]]
    print(
        "\nlatency, process %s (%s, CPU only, nice 10; seconds):"
        % (tag, ",".join(targets))
    )
    print("  library load + context create        %.3f" % r1["init_s"])
    print(
        "  first compile in process (%s)  %.3f   same job again: %.3f   one-time cost ~%.3f"
        % (r1["first"], first, first_again, first - first_again)
    )
    for name, xs in (
        ("cold, successful compiles", cold_ok),
        ("warm, successful compiles", warm_ok),
        ("cold, all jobs incl. refusals", cold),
        ("warm, all jobs incl. refusals", warm),
    ):
        print(
            "  %-36s n=%-3d median %.3f  p95 %.3f  max %.3f"
            % (name, len(xs), statistics.median(xs), pct(xs, 95), max(xs))
        )
    slow = sorted(((r1["cold"][k], k) for k in ok_labels), reverse=True)[:5]
    print("  slowest cold: " + ", ".join("%s %.3f" % (k, v) for v, k in slow))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("roots", nargs="*")
    ap.add_argument("--child", nargs=2)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--targets", default="gfx1151,gfx942")
    ap.add_argument("--variants", type=int, default=3)
    a = ap.parse_args()
    build = os.path.abspath(a.build)
    if a.child:
        return child(build, a.child[0], a.child[1], a.reverse)
    paths = descriptors([os.path.abspath(r) for r in a.roots])
    if not paths:
        sys.exit("check_determinism: no descriptors under %s" % " ".join(a.roots))
    bad, _, _, tmp = run(build, paths, a.targets.split(","), a.variants)
    print("\nraw results: %s" % tmp)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
