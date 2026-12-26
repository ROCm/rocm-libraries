#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The ISA text (--emit isa) is the shipped code over a kernel tree. CPU only.

  check_isa_listing.py <build-or-prefix> <root>... [--targets gfx90a,gfx942,...] [--allow-disassembly N]

For every descriptor under the roots (recursively) at its default knobs, on each target where it passes
jitkcCheck, the ISA text is made twice: through the C API in a worker that has just compiled the same
kernel without it, and by `jitkc compile --emit isa` as the first compile of a fresh worker (LLVM's
bitcode writer behaves differently in a process's first compile). Checks:
1. side output: both compiles with the ISA give the same status, code object and key as the one without
   (the C API compile also the same metadata);
2. listing: both ISA texts are LLVM's annotated listing, checked against the code object instruction for
   instruction (the first line says so), not the disassembly the compiler falls back to when they differ;
3. fallback occupancy: the disassembly (`jitkc compile --emit isa` with JITKC_ISA_DISASSEMBLE=1) reports,
   for every kernel, the occupancy LLVM's listing reports ("; Occupancy: N").

A job's compile either succeeds or declines (JITKC_STATUS_UNSUPPORTED: the generator's jitkc.require, after
jitkcCheck passed); any other failure fails the run, and so do a descriptor jitkcCheck accepts on none of the
targets, a descriptor whose every job declines, and a run with no job compiled.

--allow-disassembly N lets up to N jobs fail check 2 (a tree that knows of listings that differ); the default
is none. Any tree can run it; jitkc registers it for its own test kernels and its kernel trees.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# isa_stats: kb/tools beside tools/, in the source tree and in an install (<datadir>/jitkc)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "kb", "tools"))

DEFAULT_TARGETS = ["gfx90a", "gfx942", "gfx950", "gfx1151", "gfx11-generic", "gfx1201"]
EMIT_ISA = 1 << 2
CHECKED = "; jitkc: LLVM's listing"
DISASSEMBLED = "; jitkc: the shipped code object, disassembled"
UNSUPPORTED = 3  # JITKC_STATUS_UNSUPPORTED: a decline, never a failure


def descriptors(roots):
    out = []
    for root in roots:
        for d, _, files in os.walk(root):
            out += [os.path.join(d, f) for f in files if f.endswith(".jitkcd.json")]
    return sorted(out)


def job_list(api, ctx, paths, targets):
    """[(label, desc_path, target)] for the default knobs on every target where jitkcCheck passes."""
    import ctypes

    jobs = []
    names = [json.load(open(p))["name"] for p in paths]
    for path in paths:
        st, k, msg = api.kernel_file(ctx, path)
        assert st == 0, msg
        kname = json.loads(api.lib.jitkcKernelSchemaJson(k).decode())["name"]
        if names.count(kname) > 1:
            kname += "[%s]" % os.path.basename(path)[: -len(".jitkcd.json")]
        for t in targets:
            _, knobs, _ = api.knobs(k)
            d = ctypes.c_void_p()
            ok = api.lib.jitkcCheck(k, knobs, t.encode(), ctypes.byref(d)) == 0
            api.take_diag(d)
            api.lib.jitkcKnobsDestroy(knobs)
            if ok:
                jobs.append(("%s@%s" % (kname, t), path, t))
        api.lib.jitkcKernelDestroy(k)
    return jobs


def child(build, jobs_file, out_file, modes):
    """Compiles every job in each mode ("plain", "isa"); writes digests and the ISA text."""
    import jitkc_ctypes as B

    api = B.Api(build)
    ctx = api.context()
    res = {}
    for label, path, target in json.load(open(jobs_file)):
        st, k, msg = api.kernel_file(ctx, path)
        assert st == 0, msg
        r = {}
        for mode in modes:
            _, kn, _ = api.knobs(k)
            api.lib.jitkcArtifactCacheClear()
            st, a, msg = api.compile(
                ctx, k, kn, target, emit=EMIT_ISA if mode == "isa" else 0
            )
            if st == 0:
                one = {
                    "status": 0,
                    "co": hashlib.sha256(api.code_object(a)).hexdigest(),
                    "key": api.key(a),
                    "md": hashlib.sha256(api.metadata(a).encode()).hexdigest(),
                }
                if mode == "isa":
                    t = api.lib.jitkcArtifactText(a, b"isa")
                    one["isa"] = t.decode("utf-8", "replace") if t else ""
                api.lib.jitkcArtifactDestroy(a)
            else:
                one = {"status": st, "diag": msg}
            api.lib.jitkcKnobsDestroy(kn)
            r[mode] = one
        api.lib.jitkcKernelDestroy(k)
        res[label] = r
    with open(out_file, "w", newline="\n") as f:
        json.dump(res, f)


def cli_isa(build, job, tmp, disassemble):
    """`jitkc compile --emit isa` (a fresh process and worker): {status, co, key, isa}."""
    import jitkc_ctypes as B

    label, path, target = job
    prefix = os.path.join(
        tmp, "%s-%d" % (hashlib.sha256(label.encode()).hexdigest()[:16], disassemble)
    )
    env = dict(os.environ)
    env.pop("JITKC_ISA_DISASSEMBLE", None)
    if disassemble:
        env["JITKC_ISA_DISASSEMBLE"] = "1"
    r = subprocess.run(
        [
            B.jitkc_path(build),
            "compile",
            path,
            "--target",
            target,
            "--emit",
            "isa",
            "-o",
            prefix,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    try:
        info = json.loads(r.stdout)
    except ValueError:
        info = {}
    if r.returncode != 0 or not info.get("ok"):
        return {"status": "failed", "diag": (r.stdout + r.stderr)[-400:]}
    with open(prefix + ".co", "rb") as f:
        co = f.read()
    with open(prefix + ".s", encoding="utf-8", errors="replace") as f:
        isa = f.read()
    return {
        "status": 0,
        "co": hashlib.sha256(co).hexdigest(),
        "key": info.get("key"),
        "isa": isa,
    }


def run_child(build, jobs_file, out_file, modes, env):
    cmd = [
        sys.executable,
        "-I",
        os.path.abspath(__file__),
        build,
        "--child",
        jobs_file,
        out_file,
        ",".join(modes),
    ]
    subprocess.run(
        (["nice", "-n", "10"] if os.name != "nt" else []) + cmd, env=env, check=True
    )
    return json.load(open(out_file))


def occupancies(text):
    """{kernel: occupancy} from an ISA text's "; Occupancy: N" lines (isa_stats)."""
    import isa_stats

    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False, newline="\n") as f:
        f.write(text)
        path = f.name
    try:
        stats = isa_stats.parse(path)
    finally:
        os.unlink(path)
    return {k: v["resources"].get("occupancy_waves_per_simd") for k, v in stats.items()}


def main():
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        child(sys.argv[1], sys.argv[i + 1], sys.argv[i + 2], sys.argv[i + 3].split(","))
        return 0
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("build")
    p.add_argument("roots", nargs="+")
    p.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    p.add_argument("--allow-disassembly", type=int, default=0)
    a = p.parse_args()
    import jitkc_ctypes as B

    api = B.Api(a.build)
    ctx = api.context()
    targets = [t for t in a.targets.split(",") if t]
    jobs = job_list(api, ctx, descriptors(a.roots), targets)
    tmp = tempfile.mkdtemp(prefix="jitkc-isa-listing-")
    jf = os.path.join(tmp, "jobs.json")
    with open(jf, "w", newline="\n") as f:
        json.dump(jobs, f)
    print("%d jobs (default knobs on %s)" % (len(jobs), ",".join(targets)))
    # "compile": failed compiles that are not declines, descriptors that never compile, an empty run
    support = []
    paths = descriptors(a.roots)
    for path in paths:
        if not any(j[1] == path for j in jobs):
            support.append(
                "%s: jitkcCheck accepts its default knobs on none of %s"
                % (path, ",".join(targets))
            )
    if not jobs:
        support.append("no jobs: nothing to check under %s" % " ".join(a.roots))
    env = dict(os.environ)
    env.pop("JITKC_ISA_DISASSEMBLE", None)
    main_run = (
        run_child(a.build, jf, os.path.join(tmp, "listing.json"), ["plain", "isa"], env)
        if jobs
        else {}
    )
    fails = {
        "compile": support,
        "side output": [],
        "listing": [],
        "fallback occupancy": [],
    }
    compiled = 0
    declined = {}
    for job in jobs:
        label = job[0]
        plain, isa = main_run[label]["plain"], main_run[label]["isa"]
        if plain["status"] != 0:
            if isa["status"] == 0:
                fails["side output"].append(
                    "%s: only the --emit isa compile succeeds" % label
                )
            elif plain["status"] != UNSUPPORTED:
                fails["compile"].append(
                    "%s: status %s: %s" % (label, plain["status"], plain.get("diag"))
                )
            else:
                declined.setdefault(job[1], []).append(label)
            continue
        fresh = cli_isa(a.build, job, tmp, False)
        dis = cli_isa(a.build, job, tmp, True)
        strip = lambda r, keys: {k: r.get(k) for k in keys}  # noqa: E731
        keys = ("status", "co", "key")
        if not (
            strip(plain, keys + ("md",)) == strip(isa, keys + ("md",))
            and strip(plain, keys) == strip(fresh, keys) == strip(dis, keys)
        ):
            fails["side output"].append(
                "%s: plain %s, C API --emit isa %s, jitkc --emit isa %s, disassembly %s"
                % (
                    label,
                    strip(plain, keys),
                    strip(isa, keys),
                    strip(fresh, keys),
                    strip(dis, keys),
                )
            )
            continue
        compiled += 1
        bad_listing = [
            "%s (%s): %s" % (label, how, r["isa"].split("\n", 1)[0][:400])
            for how, r in (("C API, warm worker", isa), ("jitkc, fresh worker", fresh))
            if not r["isa"].startswith(CHECKED)
        ]
        if bad_listing:
            fails["listing"] += bad_listing
            continue
        if not dis["isa"].startswith(DISASSEMBLED):
            fails["fallback occupancy"].append(
                "%s: JITKC_ISA_DISASSEMBLE=1 gave no disassembly" % label
            )
            continue
        # kernels only: a device function has no occupancy line in either text
        want = {k: v for k, v in occupancies(fresh["isa"]).items() if v is not None}
        got = {k: v for k, v in occupancies(dis["isa"]).items() if k in want}
        if not want or want != got:
            fails["fallback occupancy"].append(
                "%s: LLVM's listing %s, disassembly %s" % (label, want, got)
            )
    for path, labels in sorted(declined.items()):
        if len(labels) == sum(1 for j in jobs if j[1] == path):
            fails["compile"].append(
                "%s: declines on every target jitkcCheck accepts" % path
            )
    if jobs and compiled == 0 and not fails["side output"]:
        fails["compile"].append("no job compiled")
    bad = 0
    for what, lines in fails.items():
        allowed = a.allow_disassembly if what == "listing" else 0
        status = "PASS" if len(lines) <= allowed else "FAIL"
        if status == "FAIL":
            bad += 1
        if what == "compile":
            print(
                "%s compile: %d failure(s); %d of %d jobs compiled, %d declined by the generator"
                % (
                    status,
                    len(lines),
                    compiled,
                    len(jobs),
                    sum(map(len, declined.values())),
                )
            )
        else:
            print(
                "%s %s: %d of %d jobs differ%s"
                % (
                    status,
                    what,
                    len(lines),
                    len(jobs) if what == "side output" else compiled,
                    " (%d allowed)" % allowed if allowed else "",
                )
            )
        for line in lines:
            print("  " + line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
