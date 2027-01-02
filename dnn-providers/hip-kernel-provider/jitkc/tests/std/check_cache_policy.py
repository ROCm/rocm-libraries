#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cache policies of std.buffer / std.copy on every target (CPU only, no GPU).

Compiles tests/std/cache_policy for each target with each policy and reads the cache bits of the shipped code
object (llvm-objdump of the .co; the --emit isa listing when no llvm-objdump is found):

1. "default" (per access and per resource) gives the code object of the policy-free call, byte for byte.
2. "stream" and "coherent": the buffer load, the buffer -> LDS DMA and the global -> LDS copy carry the cache
   modifiers LLVM gives the global load of the policy's reference form, and the buffer store those of the global
   store (stream: !nontemporal; coherent: relaxed agent-scope atomics). The policy on the resource gives the same
   code object as the policy on each access.
3. The reference forms carry the modifiers recorded in EXPECTED per generation: a change there means LLVM's
   encoding moved, and std.target's cache_policy table needs the new bits.

  python3 tests/std/check_cache_policy.py <build-dir>
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(HERE, "cache_policy", "cache_policy.jitkcd.json")
LLVM_BIN = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib", "llvm", "bin")
# Every target std.target has facts for (tests/std/check_std.py's list).
TARGETS = [
    "gfx906",
    "gfx908",
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx1030",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
    "gfx1200",
    "gfx1201",
    "gfx1250",
    "gfx11-generic",
    "gfx12-generic",
]
GEN = {
    "gfx906": "gfx9",
    "gfx908": "gfx9",
    "gfx90a": "gfx9",
    "gfx942": "gfx940",
    "gfx950": "gfx940",
    "gfx1030": "gfx10",
}
# Cache modifiers per generation, policy and direction, as the disassembly prints them.
EXPECTED = {
    "gfx9": {"stream": ("glc slc", "glc slc"), "coherent": ("glc", "")},
    "gfx940": {"stream": ("nt", "nt"), "coherent": ("sc1", "sc1")},
    "gfx10": {"stream": ("slc", "glc slc"), "coherent": ("glc dlc", "")},
    "gfx11": {"stream": ("slc dlc", "glc slc dlc"), "coherent": ("glc", "")},
    "gfx12": {
        "stream": ("th:TH_LOAD_NT", "th:TH_STORE_NT"),
        "coherent": ("scope:SCOPE_DEV", "scope:SCOPE_DEV"),
    },
}
CPOL = re.compile(r"^(glc|slc|dlc|scc|sc0|sc1|nt|th:\S+|scope:\S+)$")


def gen_of(t):
    if t in GEN:
        return GEN[t]
    return "gfx11" if t.startswith("gfx11") else "gfx12"


def disasm(co):
    objdump = os.path.join(LLVM_BIN, "llvm-objdump")
    if not os.path.exists(objdump):
        return None
    p = subprocess.run([objdump, "-d", co], capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else None


def memory_ops(text):
    """[(kind, modifiers)] in program order. kind: bload, bstore, dma (buffer -> LDS), gl_lds (global -> LDS),
    gload, gstore (the reference forms; global stores of the result without a policy are skipped by the caller).
    """
    out = []
    for line in text.splitlines():
        code = line.split("//", 1)[0].split(";", 1)[0].strip()
        if not code:
            continue
        mn, _, ops = code.partition(" ")
        toks = [t.strip() for t in re.split(r"[\s,]+", ops) if t.strip()]
        mods = " ".join(t for t in toks if CPOL.match(t))
        lds = "lds" in toks or mn.startswith("global_load_lds")
        if mn.startswith("buffer_load"):
            out.append(("dma" if lds else "bload", mods))
        elif mn.startswith("buffer_store"):
            out.append(("bstore", mods))
        elif mn.startswith("global_load"):
            out.append(("gl_lds" if lds else "gload", mods))
        elif mn.startswith("global_store"):
            out.append(("gstore", mods))
    return out


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    jitkc = jitkc_ctypes.jitkc_path(os.path.abspath(sys.argv[1]))
    tmp = tempfile.mkdtemp(prefix="jitkc-cache-policy-")
    bad = 0
    used_objdump = False

    def compile_(t, policy, where):
        nonlocal used_objdump
        out = os.path.join(tmp, "%s.%s.%s" % (t, policy, where))
        p = subprocess.run(
            [
                jitkc,
                "compile",
                DESC,
                "--target",
                t,
                "--emit",
                "isa",
                "-o",
                out,
                "--knobs",
                json.dumps({"policy": policy, "where": where}),
            ],
            capture_output=True,
            text=True,
        )
        try:
            j = json.loads(p.stdout)
        except ValueError:
            j = {}
        if not j.get("ok"):
            return (
                None,
                None,
                (j.get("diagnostic") or p.stderr or "compile failed")[:300],
            )
        co = open(out + ".co", "rb").read()
        s = disasm(out + ".co")
        if s is None:
            s = open(out + ".s").read()
        else:
            used_objdump = True
        return co, memory_ops(s), None

    def report(t, what, ok, detail=""):
        nonlocal bad
        bad += not ok
        if not ok:
            print("FAIL %s: %s%s" % (t, what, (": " + detail) if detail else ""))

    for t in TARGETS:
        g = gen_of(t)
        bad0 = bad
        base, _, err = compile_(t, "none", "access")
        if err:
            report(t, "compile (no policy)", False, err)
            continue
        for where in ("access", "resource"):
            co, _, err = compile_(t, "default", where)
            report(
                t,
                'policy "default" on the %s is the policy-free code object' % where,
                co == base,
                err or "",
            )
        for pol in ("stream", "coherent"):
            want_load, want_store = EXPECTED[g][pol]
            co_a, ops, err = compile_(t, pol, "access")
            co_r, _, err_r = compile_(t, pol, "resource")
            if err or err_r:
                report(t, "compile %s" % pol, False, err or err_r)
                continue
            report(
                t,
                'policy "%s" on the resource equals it on each access' % pol,
                co_a == co_r,
            )
            kinds = {}
            for k, m in ops:
                kinds.setdefault(k, []).append(m)
            # LDS DMA where std.target has it: CDNA (gfx906 has the gfx9 bits and no DMA in std)
            cdna = g in ("gfx9", "gfx940") and t != "gfx906"
            gload = kinds.get("gload", [None])[0]
            # the reference store, plus on CDNA the policy-free store of the LDS results
            gstores = sorted(kinds.get("gstore", []))
            report(
                t,
                "%s: global load reference %r is %r" % (pol, gload, want_load),
                gload == want_load,
                "LLVM's encoding moved: update std.target cache_policy and EXPECTED",
            )
            report(
                t,
                "%s: global stores %r hold the reference %r"
                % (pol, gstores, want_store),
                gstores == sorted([want_store] + ([""] if cdna else [])),
                "LLVM's encoding moved: update std.target cache_policy and EXPECTED",
            )
            report(
                t,
                "%s: buffer load %r" % (pol, kinds.get("bload")),
                kinds.get("bload") == [want_load],
            )
            report(
                t,
                "%s: buffer store %r" % (pol, kinds.get("bstore")),
                kinds.get("bstore") == [want_store],
            )
            if cdna:
                report(
                    t,
                    "%s: buffer -> LDS %r" % (pol, kinds.get("dma")),
                    kinds.get("dma") == [gload],
                )
                report(
                    t,
                    "%s: global -> LDS %r" % (pol, kinds.get("gl_lds")),
                    kinds.get("gl_lds") == [gload],
                )
            else:
                report(
                    t,
                    "%s: no LDS DMA off CDNA" % pol,
                    "dma" not in kinds and "gl_lds" not in kinds,
                )
        print("%s %s (%s)" % ("ok  " if bad == bad0 else "FAIL", t, g))
    print(
        "check_cache_policy: %d targets, cache bits read from %s: %s"
        % (
            len(TARGETS),
            "llvm-objdump of the code objects" if used_objdump else "the ISA listing",
            "FAILED (%d)" % bad if bad else "ALL PASS",
        )
    )
    shutil.rmtree(tmp, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
