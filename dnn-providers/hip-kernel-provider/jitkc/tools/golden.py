#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Resource budgets and ISA rules (the gate) and a codegen change report (information only) for every kernel of a
kernel tree. No GPU.

  golden.py check  BUILD ROOT... [--targets gfx1151,gfx942,gfx950] [--kernels a,b] [-j N]   budgets + ISA rules + change report;
                                                                                             exit 1 on a budget or rule failure only
  golden.py update BUILD ROOT... [...]                                                       refresh the recorded statistics the report compares against
  golden.py budgets BUILD ROOT...                                                            budgets and ISA rules only (no report)
  golden.py budgets BUILD ROOT... --vectors all|sample:N [--seed S]                         budgets over the knob vectors
                                                                                             jitkc enumerate lists per target
                                                                                             (sample: every value of every knob
                                                                                             at least once, then a seeded fill)

BUILD is a jitkc build directory or an install prefix. The kernels are every descriptor under the ROOTs
(recursively).

- **Budgets** (hand-written, the only gate): properties someone decided a kernel must keep, e.g.
  `scratch_bytes <= 0`, `vgpr_spill <= 0`, `occupancy >= 8`. The default (kb/policy/budgets.json: no scratch, no
  spills) applies to every kernel x target; a kernel that needs something else says so, with its reason, in its own
  `<kernel>.test.json` beside its descriptor (`budgets`: target or glob, limits, `why`; kb/tools/kernel_policy.py).
  A budget failure is a regression. It catches, for example, a compiler bump that turns a kernel's 0 B of scratch
  into 12 B with no warning.
- **ISA rules** (hand-written, also a gate): bounds on counts in the shipped code object's instructions at
  descriptor-default knobs, per kernel or per innermost loop, from the kernel's `<kernel>.test.json` (`isa`: target
  or glob, `where` kernel / each_loop / loop[N], one selector: `count` an isa_stats counter or glob of counters,
  `mnemonic` a regex the mnemonic matches in full, `match` a regex searched in "mnemonic operands"; `min` / `max`;
  `why`). E.g. "at least 4 v_mfma per loop", "no accvgpr copies in the hot loop", "no 32-bit LDS reads". A failure
  names the kernel, target, rule, observed value and toolchain. Not applied to `--vectors` (other knob vectors have
  other loops).
- **Change report** (information only, never fails): <kernel>.golden.json beside the descriptor records, per kernel x target at
  descriptor-default knobs, the resources (VGPR/SGPR/AGPR, LDS, scratch, spills, occupancy) and instruction counts
  (totals and per innermost loop) from `jitkc compile --emit isa` + kb/tools/isa_stats.py. `check` prints what changed
  so reviewers can see the effect of a change on generated code. A change is not a failure: it cannot tell an
  intended change from a regression. If a value matters, make it a budget.

The toolchain id (SDK version + clang/LLVM revision; no paths) is recorded with the statistics; when they differ
from this build's toolchain, the report says so.
"""
import argparse
import concurrent.futures as cf
import fnmatch
import json
import os
import random
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(B, "kb", "tools"))
import jitkc_ctypes  # noqa: E402
import isa_stats  # noqa: E402
import kernel_policy  # noqa: E402

DEFAULT_TARGETS = ["gfx1151", "gfx11-generic", "gfx942", "gfx950"]
RESOURCE_KEYS = (
    "vgpr",
    "agpr",
    "sgpr",
    "lds_bytes",
    "scratch_bytes",
    "vgpr_spill",
    "sgpr_spill",
    "sgpr_spill_lanes",
    "sgpr_spill_memory",
)
COUNT_KEYS = re.compile(
    r"^(instructions|matrix|valu|salu|barrier|s_waitcnt|scratch_ops|branch|scalar_load|cache_invalidate|vopd_pairs|"
    r"(global|buffer|flat|scratch|lds)\.\w+\.\w+)$"
)
SCHEMA = "jitkc.golden/v0"


# ------------------------------------------------------------------------------------------- toolchain
def sdk_version(rocm):
    """The SDK's version, never its path (goldens are shared between machines): TheRock's package version
    (share/therock/therock_manifest.json), else .info/version, else the install directory's name.
    """
    try:
        v = json.load(
            open(os.path.join(rocm, "share", "therock", "therock_manifest.json"))
        ).get("rocm_package_version")
        if v:
            return v
    except (OSError, ValueError):
        pass
    try:
        v = open(os.path.join(rocm, ".info", "version")).read().strip()
        if v:
            return v
    except OSError:
        pass
    return os.path.basename(os.path.realpath(rocm))


def toolchain(build, rocm=None):
    """What compiled the goldens: the version of the SDK jitkc links (--rocm, else the build's CMakeCache, else
    $ROCM_PATH) and its LLVM revision."""
    try:
        for line in open(os.path.join(build, "CMakeCache.txt")):
            if line.startswith("ROCM_PATH:") and not rocm:
                rocm = line.split("=", 1)[1].strip()
    except OSError:
        pass
    rocm = rocm or os.environ.get("ROCM_PATH")
    rev = None
    if rocm:
        try:
            out = subprocess.run(
                [os.path.join(rocm, "lib", "llvm", "bin", "clang"), "--version"],
                capture_output=True,
                text=True,
            ).stdout
            m = re.search(r"llvm-project\.git ([0-9a-f]{12,40})", out)
            rev = m.group(1)[:12] if m else out.splitlines()[0]
        except OSError:
            pass
    return {"sdk": sdk_version(rocm) if rocm else None, "llvm_revision": rev}


def toolchain_str(t):
    return "%s (llvm %s)" % (t.get("sdk") or "?", t.get("llvm_revision"))


# ------------------------------------------------------------------------------------------- measure
def descriptors(roots, kernels=None):
    """[(key, descriptor path)]: the key is the kernel name, or "name[file stem]" for each of several descriptors
    of one kernel (one per parameter list), so every descriptor is measured and reported. --kernels filters by name.
    """
    out = []
    paths = []
    for root in roots:
        for d, _, files in os.walk(root):
            paths += [os.path.join(d, f) for f in files if f.endswith(".jitkcd.json")]
    named = [(json.load(open(d))["name"], d) for d in sorted(paths)]
    count = {}
    for name, _ in named:
        count[name] = count.get(name, 0) + 1
    for name, d in named:
        if kernels and name not in kernels:
            continue
        stem = os.path.basename(d)[: -len(".jitkcd.json")]
        out.append((name if count[name] == 1 else "%s[%s]" % (name, stem), d))
    return out


def compile_result(stdout):
    """The JSON object `jitkc compile` printed on stdout ({} when there is none). Text before it (a warning
    line) is skipped: the object is the last line that starts with '{' through the end.
    """
    lines = stdout.splitlines()
    for i in reversed([i for i, l in enumerate(lines) if l.startswith("{")]):
        try:
            v = json.loads("\n".join(lines[i:]))
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            continue
    return {}


def compile_failure(info, stderr, rc):
    """One line naming why a compile failed: the CLI's diagnostic (with its stage and status), else the last
    non-empty stderr line, else the exit code. Never a line of the JSON itself."""
    msg = info.get("diagnostic") or info.get("error") or info.get("message")
    if isinstance(msg, dict):
        msg = msg.get("message") or json.dumps(msg, sort_keys=True)
    if msg:
        where = "/".join(str(info[k]) for k in ("stage", "status") if info.get(k))
        text = ("%s: %s" % (where, msg)) if where else str(msg)
    else:
        err = [l.strip() for l in (stderr or "").splitlines() if l.strip()]
        text = err[-1] if err else "compile failed rc=%d" % rc
    return " ".join(text.split())[:300]


def measure(build, desc, target, tmp, knobs=None, isa=False):
    """One kernel x target at default knobs (or `knobs`) -> {resources, totals, loops} or {unsupported: reason}.
    isa: also "_isa", isa_stats with instruction text (for check_isa)."""
    name = os.path.basename(desc)[: -len(".jitkcd.json")]
    prefix = os.path.join(tmp, "%s.%s" % (name, target))
    r = subprocess.run(
        [
            jitkc_ctypes.jitkc_path(build),
            "compile",
            desc,
            "--target",
            target,
            "-o",
            prefix,
            "--emit",
            "isa",
        ]
        + (["--knobs", json.dumps(knobs)] if knobs else []),
        capture_output=True,
        text=True,
    )
    info = compile_result(r.stdout)
    if r.returncode != 0 or not info.get("ok"):
        return {"unsupported": compile_failure(info, r.stderr, r.returncode)}
    res = info.get("resources", {})
    stats = isa_stats.parse(prefix + ".s")
    k = (
        next(iter(stats.values()))
        if stats
        else {"resources": {}, "totals": {}, "inner_loops": []}
    )
    out = {"resources": {key: res.get(key, 0) for key in RESOURCE_KEYS}}
    occ = k["resources"].get("occupancy_waves_per_simd")
    if occ is not None:
        out["resources"]["occupancy"] = occ
    out["totals"] = {
        key: v for key, v in sorted(k["totals"].items()) if COUNT_KEYS.match(key)
    }
    out["loops"] = [
        {key: v for key, v in sorted(l["counts"].items()) if COUNT_KEYS.match(key)}
        for l in k["inner_loops"]
    ]
    if isa:
        # the full statistics with instruction text, for the ISA rules; never recorded (cmd_update drops it)
        out["_isa"] = next(
            iter(isa_stats.parse(prefix + ".s", text=True).values()), None
        )
    return out


def measure_all(build, roots, targets, kernels, jobs):
    with tempfile.TemporaryDirectory(prefix="jitkc-golden-") as tmp:
        work = [(n, d, t) for n, d in descriptors(roots, kernels) for t in targets]
        with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
            futs = {
                (n, t): ex.submit(measure, build, d, t, tmp, None, True)
                for n, d, t in work
            }
        result = {}
        for (n, t), f in futs.items():
            result.setdefault(n, {})[t] = f.result()
        return result


# ------------------------------------------------------------------------------------------- budgets
def check_budget(kernel, target, resources, budget, tc):
    """-> list of failure lines naming kernel, target, toolchain."""
    out = []
    for key, lim in budget.items():
        v = resources.get(key)
        if v is None:
            continue
        if "max" in lim and v > lim["max"]:
            out.append(
                "BUDGET %s on %s: %s = %s exceeds the budget %s <= %s%s [toolchain %s]"
                % (
                    kernel,
                    target,
                    key,
                    v,
                    key,
                    lim["max"],
                    (" (" + lim["why"] + ")") if lim.get("why") else "",
                    tc,
                )
            )
        if "min" in lim and v < lim["min"]:
            out.append(
                "BUDGET %s on %s: %s = %s is below the budget %s >= %s [toolchain %s]"
                % (kernel, target, key, v, key, lim["min"], tc)
            )
    return out


# ------------------------------------------------------------------------------------------- ISA rules
def rule_text(r):
    """'each_loop count matrix >= 4' style description of one rule."""
    sel = next(k for k in ("count", "mnemonic", "match") if k in r)
    bounds = " and ".join(
        b
        for b in (
            ("<= %d" % r["max"]) if "max" in r else "",
            (">= %d" % r["min"]) if "min" in r else "",
        )
        if b
    )
    return "%s %s %r %s" % (r.get("where", "kernel"), sel, r[sel], bounds)


def rule_value(r, scope):
    """The rule's observed value in one scope (a kernel or a loop: {"counts" | "totals", "text"})."""
    counts = scope.get("counts", scope.get("totals", {}))
    if "count" in r:
        return sum(v for k, v in counts.items() if fnmatch.fnmatchcase(k, r["count"]))
    text = scope.get("text", [])
    if "mnemonic" in r:
        rx = re.compile(r["mnemonic"])
        return sum(1 for t in text if rx.fullmatch(t.split(" ", 1)[0]))
    rx = re.compile(r["match"])
    return sum(1 for t in text if rx.search(t))


def check_isa(kernel, target, isa, rules, tc):
    """-> failure lines naming kernel, target, rule, observed value, toolchain. isa: isa_stats.parse(text=True) of
    the kernel (None: no kernel body in the listing)."""
    out = []
    for r in rules:
        where = r.get("where", "kernel")
        why = (" (" + r["why"] + ")") if r.get("why") else ""
        if isa is None:
            out.append(
                "ISA %s on %s: no kernel body in the ISA listing for rule %s%s [toolchain %s]"
                % (kernel, target, rule_text(r), why, tc)
            )
            continue
        loops = isa.get("inner_loops", [])
        if where == "kernel":
            scopes = [("kernel", isa)]
        elif where == "each_loop":
            scopes = [("loop[%d] %s" % (i, l["label"]), l) for i, l in enumerate(loops)]
        else:
            i = int(where[5:-1])
            scopes = (
                [("loop[%d] %s" % (i, loops[i]["label"]), loops[i])]
                if i < len(loops)
                else []
            )
        if not scopes:
            out.append(
                "ISA %s on %s: rule %s: the ISA has %d innermost loop(s), none to check%s [toolchain %s]"
                % (kernel, target, rule_text(r), len(loops), why, tc)
            )
            continue
        for name, scope in scopes:
            v = rule_value(r, scope)
            if ("max" in r and v > r["max"]) or ("min" in r and v < r["min"]):
                out.append(
                    "ISA %s on %s: %s: observed %d, rule %s%s [toolchain %s]"
                    % (kernel, target, name, v, rule_text(r), why, tc)
                )
    return out


# ------------------------------------------------------------------------------------------- drift
def diff_entry(old, new):
    lines = []
    if "unsupported" in old or "unsupported" in new:
        if old.get("unsupported") != new.get("unsupported"):
            lines.append(
                "support: %r -> %r"
                % (
                    old.get("unsupported", "compiles"),
                    new.get("unsupported", "compiles"),
                )
            )
        return lines
    for sec in ("resources", "totals"):
        a, b = old.get(sec, {}), new.get(sec, {})
        for k in sorted(set(a) | set(b)):
            if a.get(k, 0) != b.get(k, 0):
                lines.append(
                    "%s.%s: %s -> %s (%+d)"
                    % (sec, k, a.get(k, 0), b.get(k, 0), b.get(k, 0) - a.get(k, 0))
                )
    la, lb = old.get("loops", []), new.get("loops", [])
    if len(la) != len(lb):
        lines.append("inner loops: %d -> %d" % (len(la), len(lb)))
    for i, (a, b) in enumerate(zip(la, lb)):
        for k in sorted(set(a) | set(b)):
            if a.get(k, 0) != b.get(k, 0):
                lines.append(
                    "loop[%d].%s: %s -> %s (%+d)"
                    % (i, k, a.get(k, 0), b.get(k, 0), b.get(k, 0) - a.get(k, 0))
                )
    return lines


def golden_path(desc):
    """<kernel>.golden.json beside the descriptor."""
    return desc[: -len(".jitkcd.json")] + ".golden.json"


def cmd_update(a, tc):
    data = measure_all(a.build, a.roots, a.targets, a.kernels, a.jobs)
    desc_of = dict(descriptors(a.roots, a.kernels))
    for kernel, per in sorted(data.items()):
        gp = golden_path(desc_of[kernel])
        old = json.load(open(gp)) if os.path.exists(gp) else {"targets": {}}
        targets = dict(old.get("targets", {}))
        targets.update(
            {t: {k: v for k, v in e.items() if k != "_isa"} for t, e in per.items()}
        )
        json.dump(
            {
                "schema": SCHEMA,
                "kernel": kernel,
                "knobs": "descriptor defaults",
                "toolchain": tc,
                "targets": targets,
            },
            open(gp, "w", newline="\n"),
            indent=1,
            sort_keys=True,
        )
        open(gp, "a", newline="\n").write("\n")
    print(
        "golden: wrote %d kernels x %s [toolchain %s]"
        % (len(data), ",".join(a.targets), toolchain_str(tc))
    )
    return 0


def cmd_check(a, tc, drift=True):
    data = measure_all(a.build, a.roots, a.targets, a.kernels, a.jobs)
    desc_of = dict(descriptors(a.roots, a.kernels))
    fails, drifts, n = [], [], 0
    gold_tc = None
    for kernel, per in sorted(data.items()):
        gp = golden_path(desc_of[kernel])
        gold = json.load(open(gp)) if os.path.exists(gp) else None
        if gold:
            gold_tc = gold.get("toolchain")
        elif drift:
            drifts.append(
                "CHANGED %s: no recorded statistics (golden.py update BUILD ROOT --kernels %s)"
                % (kernel, kernel)
            )
        # every target gets its budgets and ISA rules, also for a kernel with no recorded statistics
        for target, new in sorted(per.items()):
            n += 1
            if "resources" in new:
                fails += check_budget(
                    kernel,
                    target,
                    new["resources"],
                    kernel_policy.budget_for(desc_of[kernel], target),
                    toolchain_str(tc),
                )
                fails += check_isa(
                    kernel,
                    target,
                    new.get("_isa"),
                    kernel_policy.isa_rules_for(desc_of[kernel], target),
                    toolchain_str(tc),
                )
            if not drift or gold is None:
                continue
            old = gold["targets"].get(target)
            if old is None:
                drifts.append(
                    "CHANGED %s on %s: no recorded statistics for this target"
                    % (kernel, target)
                )
                continue
            d = diff_entry(old, new)
            if d:
                drifts.append(
                    "CHANGED %s on %s (information only):\n    " % (kernel, target)
                    + "\n    ".join(d)
                )
    for line in fails + drifts:
        print(line)
    if (fails or drifts) and gold_tc and gold_tc != tc:
        print(
            "NOTE: the recorded statistics come from %s; this build uses %s, so the toolchain change is a likely cause."
            % (toolchain_str(gold_tc), toolchain_str(tc))
        )
    if drifts:
        print(
            "The changes above are information only. To record the new values: golden.py update BUILD ROOT...."
        )
    print(
        "golden: %d kernel x target checked; %d budget / ISA rule failures; %d changed (information only) [toolchain %s]"
        % (n, len(fails), len(drifts), toolchain_str(tc))
    )
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------- catalog budgets
def enumerate_vectors(build, desc, target):
    """Every knob vector valid on target (jitkc enumerate), in its order."""
    r = subprocess.run(
        [jitkc_ctypes.jitkc_path(build), "enumerate", desc, "--target", target],
        capture_output=True,
        text=True,
    )
    info = compile_result(r.stdout)
    if r.returncode != 0 or not info.get("ok"):
        raise RuntimeError(compile_failure(info, r.stderr, r.returncode))
    return info.get("variants", [])


def stratified(vectors, n, seed):
    """At most n vectors that together take every value of every knob at least once (when n allows), then a
    seeded random fill; all of them when there are at most n. Order: the enumeration's.
    """
    if n is None or len(vectors) <= n:
        return list(range(len(vectors)))
    rnd = random.Random(seed)
    chosen, seen = set(), set()
    # greedy cover of (knob, value) pairs, most uncovered pairs first
    pairs = [set((k, json.dumps(v)) for k, v in vec.items()) for vec in vectors]
    while len(chosen) < n:
        best, gain = None, 0
        for i, ps in enumerate(pairs):
            if i in chosen:
                continue
            g = len(ps - seen)
            if g > gain:
                best, gain = i, g
        if best is None:
            break
        chosen.add(best)
        seen |= pairs[best]
    rest = [i for i in range(len(vectors)) if i not in chosen]
    rnd.shuffle(rest)
    chosen.update(rest[: max(0, n - len(chosen))])
    return sorted(chosen)


def cmd_catalog_budgets(a, tc):
    """The budgets over each kernel's knob vectors on each target (every vector, or a stratified sample)."""
    sample = None if a.vectors == "all" else int(a.vectors.split(":", 1)[1])
    fails, n, skipped, lines = [], 0, 0, []
    with tempfile.TemporaryDirectory(prefix="jitkc-golden-") as tmp:
        for kernel, desc in descriptors(a.roots, a.kernels):
            for target in a.targets:
                try:
                    vectors = enumerate_vectors(a.build, desc, target)
                except RuntimeError as e:
                    lines.append("SKIP %s on %s: %s" % (kernel, target, e))
                    continue
                pick = stratified(vectors, sample, a.seed)
                bad = 0
                for i in pick:
                    res = measure(a.build, desc, target, tmp, vectors[i])
                    n += 1
                    if "resources" not in res:
                        skipped += 1  # declined by the generator (jitkc.require): not a shipped vector
                        continue
                    f = check_budget(
                        "%s %s" % (kernel, json.dumps(vectors[i], sort_keys=True)),
                        target,
                        res["resources"],
                        kernel_policy.budget_for(desc, target),
                        toolchain_str(tc),
                    )
                    bad += bool(f)
                    fails += f
                lines.append(
                    "%s on %s: %d of %d vectors checked, %d over budget"
                    % (kernel, target, len(pick), len(vectors), bad)
                )
    for line in lines + fails:
        print(line)
    print(
        "golden budgets (%s vectors): %d kernel x target x vector checked, %d declined by the generator; %d budget "
        "failures [toolchain %s]"
        % (a.vectors, n, skipped, len(fails), toolchain_str(tc))
    )
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("cmd", choices=["check", "update", "budgets"])
    p.add_argument("build")
    p.add_argument(
        "roots",
        nargs="+",
        help="kernel tree directories (searched recursively for descriptors)",
    )
    p.add_argument(
        "--rocm",
        help="the SDK jitkc links (default: the build's CMakeCache, else $ROCM_PATH)",
    )
    p.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    p.add_argument("--kernels", default="")
    p.add_argument("-j", "--jobs", type=int, default=1)
    p.add_argument(
        "--vectors",
        default="defaults",
        help="budgets only: defaults (descriptor-default knobs), all (every valid vector), or sample:N (N per "
        "kernel x target: every value of every knob at least once, then a seeded random fill)",
    )
    p.add_argument("--seed", type=int, default=1, help="the sample's random fill")
    a = p.parse_args()
    if a.vectors != "defaults" and not (
        a.vectors == "all" or re.fullmatch(r"sample:\d+", a.vectors)
    ):
        p.error("--vectors must be defaults, all or sample:N")
    if a.vectors != "defaults" and a.cmd != "budgets":
        p.error("--vectors applies to golden.py budgets")
    a.roots = [os.path.abspath(r) for r in a.roots]
    a.targets = [t for t in a.targets.split(",") if t]
    a.kernels = set(k for k in a.kernels.split(",") if k) or None
    tc = toolchain(a.build, a.rocm)
    if a.cmd == "update":
        return cmd_update(a, tc)
    if a.vectors != "defaults":
        return cmd_catalog_budgets(a, tc)
    return cmd_check(a, tc, drift=(a.cmd == "check"))


if __name__ == "__main__":
    sys.exit(main())
