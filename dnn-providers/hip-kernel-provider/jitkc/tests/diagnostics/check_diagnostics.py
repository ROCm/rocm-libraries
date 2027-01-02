#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Regression checks for jitkc's agent-facing diagnostics. CPU only (no GPU needed).

Each case compiles tests/diagnostics/diag.jitkc (knob `case` picks one deliberate mistake) with jitkc
and asserts the JSON result: status, and the diagnostic text including the kernel lines. The
launch-time LDS check goes through libjitkc.so with ctypes.

  python3 tests/diagnostics/check_diagnostics.py <build-dir>      # from the jitkc root
"""
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(HERE, "diag.jitkcd.json")
DESC_DYN = os.path.join(HERE, "diag_dynparam.jitkcd.json")
DESC_MOD = os.path.join(HERE, "mod.jitkcd.json")


def jitkc(build, *args):
    """Runs jitkc; returns (json, stderr). Fails the check if stdout is not one JSON document."""
    p = subprocess.run(
        [jitkc_ctypes.jitkc_path(build), *args], capture_output=True, text=True
    )
    try:
        return json.loads(p.stdout), p.stderr
    except json.JSONDecodeError:
        return {
            "ok": None,
            "diagnostic": "stdout is not JSON: " + p.stdout[:200],
        }, p.stderr


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    tmp = tempfile.mkdtemp(prefix="jitkc-diag-")
    failures = []

    def check(name, ok, detail=""):
        print(
            "%-34s %s%s" % (name, "PASS" if ok else "FAIL", "" if ok else "  " + detail)
        )
        if not ok:
            failures.append(name)

    def compile_case(case, target="gfx1151", *extra, desc=DESC):
        return jitkc(
            build,
            "compile",
            desc,
            "--target",
            target,
            "--knob",
            "case=" + case,
            "-o",
            os.path.join(tmp, case + "." + target),
            *extra
        )

    def expect(name, j, ok, status=None, *needles):
        d = j.get("diagnostic", "")
        good = (
            j.get("ok") is ok
            and (status is None or j.get("status") == status)
            and all(n in d for n in needles)
        )
        check(name, good, json.dumps(j)[:400])

    # 1. `==` / `<` on device values raise at the kernel line.
    j, _ = compile_case("eq")
    expect(
        "eq: identity compare raises",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:12:",
        "a:eq(b)",
    )
    j, _ = compile_case("lt")
    expect(
        "lt: relational op raises",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:14:",
        "a:lt(b)",
    )

    # 2. A value escaping a for_ body names both kernel lines.
    j, _ = compile_case("escape")
    expect(
        "escape: use and def lines",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:20:",
        "defined at diag.jitkc:18",
    )

    # 3. print goes to stderr with the kernel line; stdout stays JSON.
    j, err = compile_case("print")
    check("print: stdout is JSON, ok", j.get("ok") is True, json.dumps(j)[:200])
    check(
        "print: stderr has kernel line",
        "[diag.jitkc:22] tile\t16\t<%" in err,
        repr(err[:200]),
    )

    # 4. Target table: explicit facts, unknown targets are errors.
    j, _ = compile_case("ok", "gfx1037")
    expect(
        "target: unknown is an error",
        j,
        False,
        "unsupported",
        "unknown target 'gfx1037'",
    )
    j, _ = compile_case("wmma", "gfx1030")
    expect("target: gfx1030 has no WMMA", j, False, None, "needs WMMA")
    for t in ("gfx1151", "gfx1250", "gfx11-generic", "gfx12-generic"):
        j, _ = compile_case("wmma", t)
        expect("target: %s has WMMA" % t, j, True)
    for t, wave in (("gfx90a", 64), ("gfx942", 64), ("gfx1201", 32)):
        j, _ = compile_case("ok", t)
        check(
            "target: %s wave%d" % (t, wave),
            j.get("ok") is True and j["resources"]["wavefront_size"] == wave,
            json.dumps(j)[:300],
        )

    # 5. LDS over the target limit: JITKC_STATUS_UNSUPPORTED with the numbers.
    j, _ = compile_case("lds")
    expect(
        "lds: static overflow (backend)",
        j,
        False,
        "unsupported",
        "resource limit: LDS",
        "80000",
        "65536",
    )
    j, _ = compile_case("lds", "gfx950")
    check("lds: 80000 bytes fit gfx950", j.get("ok") is True, json.dumps(j)[:300])
    j, _ = compile_case("lds_small", "gfx1151", "--knob", "dyn=65536")
    expect(
        "lds: static + dynamic (knob)",
        j,
        False,
        "unsupported",
        "256 bytes of static LDS + 65536 bytes of dynamic",
    )
    check_launch_lds(build, tmp, check)

    # 6. jitkc hipdnn --arch: defaults to gfx1151, takes a list, rejects unknown archs.
    rms = os.path.join(ROOT, "tests", "kernels", "rownorm", "rownorm.jitkcd.json")
    j, _ = jitkc(build, "hipdnn", rms, "-o", os.path.join(tmp, "h1"))
    check(
        "hipdnn: default arch gfx1151",
        j.get("ok") is True and j.get("archs") == ["gfx1151"],
        json.dumps(j)[:300],
    )
    kdp_path = os.path.join(tmp, "h1", "rownorm.kdp.json")
    kdp = json.load(open(kdp_path)) if os.path.isfile(kdp_path) else {}
    check(
        "hipdnn: JIT KDP arch names the target",
        kdp.get("arch") == ["gfx1151"],
        json.dumps({k: v for k, v in kdp.items() if k != "kernelDescriptors"})[:300],
    )
    j, _ = jitkc(
        build, "hipdnn", rms, "-o", os.path.join(tmp, "h2"), "--arch", "gfx1151,gfx950"
    )
    check(
        "hipdnn: --arch list",
        j.get("ok") is True and j.get("archs") == ["gfx1151", "gfx950"],
        json.dumps(j)[:300],
    )
    j, _ = jitkc(
        build, "hipdnn", rms, "-o", os.path.join(tmp, "h3"), "--arch", "gfx9999"
    )
    expect("hipdnn: unknown arch rejected", j, False, None, "unknown target 'gfx9999'")
    check_hipdnn_notes(build, tmp, rms, check, expect)

    # 7. Integer `//` and the unsigned ops lower to the expected LLVM instructions.
    j, _ = compile_case("intops", "gfx1151", "--emit", "llvm")
    ll = open(os.path.join(tmp, "intops.gfx1151.ll")).read() if j.get("ok") else ""
    for ins in ("sdiv", "udiv", "urem", "lshr", "icmp ult"):
        check("intops: llvm has '%s'" % ins, ins in ll, json.dumps(j)[:200])
    j, _ = compile_case("fidiv")
    expect(
        "intops: float // raises",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:35:",
        "use '/'",
    )

    # 7b. Explicit loop-carried values (jitkc.for_ iter_args): arity and type mismatches name the loop
    # line and the body's lines; header phis come in declaration order after the induction variable.
    j, _ = compile_case("iter_ok", "gfx1151", "--emit", "bir")
    bir = open(os.path.join(tmp, "iter_ok.gfx1151.bir")).read() if j.get("ok") else ""
    check(
        "iter_args: compiles, BIR yields two",
        j.get("ok") is True and "yield %" in bir,
        json.dumps(j)[:300],
    )
    j, _ = compile_case("iter_arity")
    expect(
        "iter_args: arity mismatch",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:47:",
        "returns 1 value(s) but the loop carries 2",
        "loop body: diag.jitkc:47-52",
    )
    j, _ = compile_case("iter_type")
    expect(
        "iter_args: type mismatch",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:47:",
        "carried value #2 is f32",
        "returns i32",
    )

    # 7d. jitkc.var storage above the register file compiles (declared is not live), with a warning.
    j, _ = compile_case("var_big", "gfx1151")
    check(
        "var_big: compiles with a warning",
        j.get("ok") is True
        and any("jitkc.var storage is 1280 bytes" in w for w in j.get("warnings", [])),
        json.dumps(j)[:300],
    )

    # 7e. Native multi-index GEP: LLVM's multi-index IR form, and a diagnostic for too many indices.
    j, _ = compile_case("gep", "gfx1151", "--emit", "llvm,bir")
    ll = open(os.path.join(tmp, "gep.gfx1151.ll")).read() if j.get("ok") else ""
    bir = open(os.path.join(tmp, "gep.gfx1151.bir")).read() if j.get("ok") else ""
    check(
        "gep: BIR gep over the array type",
        "gep [16 x [8 x f32]]," in bir,
        json.dumps(j)[:300],
    )
    os.environ["JITKC_LLVM_PREOPT"] = "1"  # the module as emitted, before O3
    j2, _ = jitkc(
        build,
        "compile",
        DESC,
        "--target",
        "gfx1151",
        "--knob",
        "case=gep",
        "-o",
        os.path.join(tmp, "gep_pre"),
        "--emit",
        "llvm",
    )
    del os.environ["JITKC_LLVM_PREOPT"]
    pre = open(os.path.join(tmp, "gep_pre.ll")).read() if j2.get("ok") else ""
    check(
        "gep: emits getelementptr inbounds [16 x [8 x float]], p, 0, i, j",
        j.get("ok") is True
        and "getelementptr inbounds [16 x [8 x float]], ptr addrspace(3) @__jitkc_lds_"
        in pre
        and "getelementptr [16 x [8 x float]]" in pre,
        json.dumps(j2)[:300],
    )
    j, _ = compile_case("gep_bad")
    expect(
        "gep: too many indices",
        j,
        False,
        "kernel generation failed",
        "4 indices for '[4 x [4 x f32]]' (1 to 3",
    )

    # 7e'. An i1 index (a comparison result) is refused: the GEP would sign-extend true to -1.
    j, _ = compile_case("ptr_i1")
    expect(
        "ptr_add: i1 index refused",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:91:",
        "ptr_add: the index is i1",
    )

    # 7f. Kernels contain no LLVM IR text: jitkc.ir_function does not exist, and jitkc.call takes only a
    # jitkc.func handle. Both are clean diagnostics at the kernel line.
    j, _ = compile_case("no_ir_text")
    expect(
        "no IR text: jitkc.ir_function is gone",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:74:",
        "attempt to call a nil value (field 'ir_function')",
    )
    j, _ = compile_case("no_call_text")
    expect(
        "no IR text: jitkc.call needs a jitkc.func",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:76:",
        "jitkc.call: the first argument must be a jitkc.func handle, got a string",
    )

    # 7g. If with results: one if.end phi per result in return order ([then value, then end], [else value,
    # else end]); numbers take the other body's type; mismatches name the if line and both bodies' lines.
    os.environ["JITKC_LLVM_PREOPT"] = "1"
    j, _ = compile_case("ifres", "gfx1151", "--emit", "llvm,bir")
    del os.environ["JITKC_LLVM_PREOPT"]
    pre = open(os.path.join(tmp, "ifres.gfx1151.ll")).read() if j.get("ok") else ""
    bir = open(os.path.join(tmp, "ifres.gfx1151.bir")).read() if j.get("ok") else ""
    phis = re.findall(
        r"= phi (\w+) \[ %\d+, %if\.then\d* \], \[ ([^,]+), %if\.else\d* \]", pre
    )
    check(
        "if results: two merge phis in return order",
        j.get("ok") is True and phis == [("float", "0.000000e+00"), ("i32", "7")],
        json.dumps(j)[:300] + " " + str(phis),
    )
    check(
        "if results: BIR if with two results and yields",
        re.search(r"%\d+ : f32, %\d+ : i32 = if ", bir) is not None
        and bir.count("yield ") >= 2,
        bir[:400],
    )
    j, _ = compile_case("ifres_count")
    expect(
        "if results: count mismatch",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:78:",
        "the then body returns 1 value(s) but the else body 2",
        "then body: diag.jitkc:78-82, else body: diag.jitkc:82-85",
    )
    j, _ = compile_case("ifres_type")
    expect(
        "if results: type mismatch",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:78:",
        "result #2 is f32 in the then body (built at diag.jitkc:",
        "but i32 in the else body",
        "then body: diag.jitkc:78-82",
    )
    j, _ = compile_case("ifres_noelse")
    expect(
        "if results: need an else body",
        j,
        False,
        "kernel generation failed",
        "diag.jitkc:89:",
        "the then body returns 1 value(s) but the if has no else body",
    )

    # 8. Modules (jitkc.import): diagnostics name the module file and line, the key covers module text.
    check_modules(build, tmp, check, expect)

    # 9. jitkc hipdnn output is self-contained: imported modules go to <out>/jitkc_modules, and the
    # copied descriptor compiles without the source tree's std with the same artifact key.
    check_hipdnn_bundle(build, tmp, check)
    # 9b. hipdnn.auxiliaries: each auxiliary ships as its own bundle under <out>/jitkc_aux/<name>/, named on every
    # UKD in the KMD field jitkc_auxiliaries, and compiles from there with the source's key.
    check_hipdnn_auxiliaries(build, tmp, check, expect)

    # 10. The kernel file's language: jkl. A jkl-era `language: lua` says to write `language: jkl`.
    check_language(build, tmp, check, expect)

    # 11. CRLF line endings (a Windows autocrlf checkout): the kernel file, its modules and the descriptor
    # read as their LF form, with the same key, code object and diagnostic lines.
    check_line_endings(build, tmp, check, expect)

    # 12. compile -o: the output prefix's directory is created, and a file that cannot be written fails the
    # command instead of being listed as written.
    prefix = os.path.join(tmp, "new", "dir", "ok")
    j, _ = jitkc(build, "compile", DESC, "--target", "gfx1151", "-o", prefix)
    check(
        "compile -o: creates the directory",
        j.get("ok") is True
        and all(os.path.isfile(f) for f in j.get("files", []))
        and j.get("files") == [prefix + ".co", prefix + ".json"],
        json.dumps(j)[:400],
    )
    blocker = os.path.join(tmp, "a_file")
    with open(blocker, "w") as f:
        f.write("x")
    j, _ = jitkc(
        build, "compile", DESC, "--target", "gfx1151", "-o", os.path.join(blocker, "ok")
    )
    expect(
        "compile -o: unwritable path fails",
        j,
        False,
        None,
        "cannot write " + os.path.join(blocker, "ok") + ".co",
    )
    check(
        "compile -o: failure names the stage",
        j.get("stage") == "write",
        json.dumps(j)[:400],
    )

    # 13. Every tree the checks above generated has names Windows opens.
    check_portable_tree(tmp, check)

    print(
        "%d failure(s)" % len(failures) if failures else "all diagnostics checks passed"
    )
    return 1 if failures else 0


def check_modules(build, tmp, check, expect):
    import shutil

    def mod(case, target="gfx1151", *extra, desc=DESC_MOD):
        return jitkc(
            build,
            "compile",
            desc,
            "--target",
            target,
            "--knob",
            "case=" + case,
            "-o",
            os.path.join(tmp, "mod_" + case + "." + target),
            *extra
        )[0]

    j = mod("ok")
    check("modules: import runs", j.get("ok") is True, json.dumps(j)[:300])
    meta = (
        json.load(open(os.path.join(tmp, "mod_ok.gfx1151.json"))) if j.get("ok") else {}
    )
    check(
        "modules: metadata lists them",
        "diagmod.good" in [m["name"] for m in meta.get("modules", [])],
        json.dumps(meta.get("modules"))[:300],
    )
    expect(
        "modules: error names module line",
        mod("err"),
        False,
        "kernel generation failed",
        "diagmod/good.lua:7:",
        "a:lt(b)",
        "mod.jitkc:14",
    )
    expect(
        "modules: escape names both",
        mod("escape"),
        False,
        "kernel generation failed",
        "mod.jitkc:18:",
        "defined at mod.jitkc:17 via diagmod/good.lua:12",
    )
    expect(
        "modules: missing lists paths",
        mod("missing"),
        False,
        None,
        "mod.jitkc:20:",
        "module 'diagmod.nothere' not found (searched:",
        "nothere.lua",
    )
    expect(
        "modules: computed name rejected",
        mod("dynamic"),
        False,
        None,
        "mod.jitkc:23:",
        "not named by a string literal",
    )
    expect(
        "modules: import cycle",
        mod("cycle"),
        False,
        None,
        "import cycle: diagmod.cyc_a -> diagmod.cyc_b -> diagmod.cyc_a",
    )
    expect(
        "modules: std not shadowed",
        mod("shadow"),
        False,
        None,
        "module 'std.shadowtest' not found",
        # the module root searched, in native form
        os.path.join(os.sep + "std", "shadowtest.lua"),
    )
    expect(
        "modules: std.wmma require",
        mod("wmma", "gfx1030"),
        False,
        "unsupported",
        "std/wmma.lua:",
        "gfx1030",
    )
    expect("modules: std.wmma on gfx1201", mod("wmma", "gfx1201"), True)

    # Key: same module text -> same key; any edit -> new key. Context roots (--module-path) and
    # --std-dir work like the descriptor's.
    work = os.path.join(tmp, "modkey")
    shutil.copytree(HERE, work, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    d = os.path.join(work, "mod.jitkcd.json")
    k1 = mod("ok", "gfx1151", desc=d).get("key")
    k2 = mod("ok", "gfx1151", desc=d).get("key")
    # A comment or layout edit keeps the key (the key hashes the module's token stream);
    # a code edit changes it.
    with open(
        os.path.join(work, "modules", "diagmod", "good.lua"), "a", newline="\n"
    ) as f:
        f.write("-- edited\n\n   \n--[[ a long\ncomment ]]\n")
    kc = mod("ok", "gfx1151", desc=d).get("key")
    gp = os.path.join(work, "modules", "diagmod", "good.lua")
    text = open(gp).read()
    with open(gp, "w", newline="\n") as f:
        f.write("local _edited = 1\n" + text)
    k3 = mod("ok", "gfx1151", desc=d).get("key")
    check("modules: key stable", k1 is not None and k1 == k2, "%s %s" % (k1, k2))
    check(
        "modules: comment edit keeps key",
        kc is not None and kc == k1,
        "%s %s" % (k1, kc),
    )
    check(
        "modules: module edit changes key",
        k3 is not None and k3 != k1,
        "%s %s" % (k1, k3),
    )
    # A descriptor without module_paths, given the root through the context instead.
    dj = json.load(open(d))
    del dj["module_paths"]
    d2 = os.path.join(work, "mod_ctx.jitkcd.json")
    json.dump(dj, open(d2, "w", newline="\n"))
    expect(
        "modules: no root -> not found",
        mod("ok", "gfx1151", desc=d2),
        False,
        None,
        "no module search roots",
    )
    expect(
        "modules: --module-path root",
        mod("ok", "gfx1151", "--module-path", os.path.join(work, "modules"), desc=d2),
        True,
    )
    # A descriptor's module root stays inside its directory, as "kernel" does; the same root given
    # by the host (--module-path, above) is fine.
    for i, bad in enumerate(
        [
            "../" + os.path.basename(work) + "/modules",
            os.path.join(work, "modules"),
            "modules/../modules",
            "C:modules",
        ]
    ):
        d3 = os.path.join(work, "mod_escape%d.jitkcd.json" % i)
        json.dump(dict(dj, module_paths=[bad]), open(d3, "w", newline="\n"))
        expect(
            "modules: module_paths '%s' refused" % bad,
            mod("ok", "gfx1151", desc=d3),
            False,
            None,
            "module_paths entry",
            "must be a relative path inside the descriptor's directory",
        )
    std2 = os.path.join(tmp, "std2")
    shutil.copytree(os.path.join(ROOT, "std"), std2)
    j = mod("wmma", "gfx1151", "--std-dir", std2)
    k4 = j.get("key")
    with open(os.path.join(std2, "wmma.lua"), "a", newline="\n") as f:
        f.write("-- edited\n")
    k4c = mod("wmma", "gfx1151", "--std-dir", std2).get("key")
    text = open(os.path.join(std2, "wmma.lua")).read()
    with open(os.path.join(std2, "wmma.lua"), "w", newline="\n") as f:
        f.write("local _edited = 1\n" + text)
    k5 = mod("wmma", "gfx1151", "--std-dir", std2).get("key")
    check(
        "modules: --std-dir comment edit keeps key",
        j.get("ok") is True and k4 == k4c,
        "%s %s" % (k4, k4c),
    )
    check(
        "modules: --std-dir edit changes key",
        j.get("ok") is True and k4 != k5,
        "%s %s" % (k4, k5),
    )
    # The std version is part of the key and must match the descriptor's pin.
    with open(os.path.join(std2, "VERSION"), "w", newline="\n") as f:
        f.write("1.99.0\n")
    k6 = mod("wmma", "gfx1151", "--std-dir", std2).get("key")
    check(
        "modules: std version changes key",
        k6 is not None and k6 != k5,
        "%s %s" % (k5, k6),
    )
    with open(os.path.join(std2, "VERSION"), "w", newline="\n") as f:
        f.write("2.0.0\n")
    pinned = os.path.join(tmp, "pin2")
    shutil.copytree(HERE, pinned, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    pj = json.load(open(os.path.join(pinned, "mod.jitkcd.json")))
    pj["std"] = "1"
    json.dump(pj, open(os.path.join(pinned, "mod.jitkcd.json"), "w", newline="\n"))
    expect(
        "modules: std pin mismatch declines",
        mod(
            "wmma",
            "gfx1151",
            "--std-dir",
            std2,
            desc=os.path.join(pinned, "mod.jitkcd.json"),
        ),
        False,
        "unsupported",
        "pins jitkc-std major 1",
        "2.0.0",
    )
    jw = mod("wmma", "gfx1151", desc=os.path.join(pinned, "mod.jitkcd.json"))
    check(
        "modules: std pin matches embedded std",
        jw.get("ok") is True and not jw.get("warnings"),
        json.dumps(jw)[:300],
    )
    jn = mod("wmma", "gfx1151")
    check(
        "modules: no pin warns",
        jn.get("ok") is True
        and any("does not pin" in w for w in jn.get("warnings", [])),
        json.dumps(jn)[:300],
    )


def check_hipdnn_notes(build, tmp, rms, check, expect):
    """hipdnn.behavior_notes / numerical_notes reach the UED as written; an unknown or repeated note fails."""
    src = os.path.dirname(rms)

    def with_notes(tag, notes):
        d = os.path.join(tmp, "notes_" + tag)
        shutil.copytree(src, d)
        p = os.path.join(d, os.path.basename(rms))
        desc = json.load(open(p))
        desc["hipdnn"].update(notes)
        json.dump(desc, open(p, "w", newline="\n"), indent=2)
        return jitkc(build, "hipdnn", p, "-o", os.path.join(d, "out"))[0], d

    j, _ = jitkc(build, "hipdnn", rms, "-o", os.path.join(tmp, "notes_none"))
    ued = json.load(open(os.path.join(tmp, "notes_none", "rownorm.ued.json")))
    check(
        "hipdnn: no notes, no UED notes",
        j.get("ok") is True
        and "behavior_notes" not in ued
        and "numerical_notes" not in ued,
        json.dumps(ued)[:300],
    )
    check(
        "hipdnn: no revision, none in the UED (hipDNN reads 1.0)",
        "revision" not in ued,
        json.dumps(ued)[:300],
    )
    j, d = with_notes("rev", {"revision": "1.1"})
    ued_rev = (
        json.load(open(os.path.join(d, "out", "rownorm.ued.json")))
        if j.get("ok")
        else {}
    )
    check(
        "hipdnn: revision copied to the UED, id unchanged",
        ued_rev.get("revision") == "1.1" and ued_rev.get("id") == ued.get("id"),
        json.dumps(j)[:300],
    )
    j, d = with_notes(
        "ok",
        {"behavior_notes": ["runtime_compilation"], "numerical_notes": []},
    )
    ued = (
        json.load(open(os.path.join(d, "out", "rownorm.ued.json")))
        if j.get("ok")
        else {}
    )
    check(
        "hipdnn: notes copied to the UED",
        ued.get("behavior_notes") == ["runtime_compilation"]
        and ued.get("numerical_notes") == [],
        json.dumps(j)[:300],
    )
    j, _ = with_notes("unknown", {"numerical_notes": ["deterministic"]})
    expect(
        "hipdnn: unknown note rejected", j, False, None, 'unknown note "deterministic"'
    )
    j, _ = with_notes(
        "twice", {"behavior_notes": ["runtime_compilation", "runtime_compilation"]}
    )
    expect("hipdnn: repeated note rejected", j, False, None, "listed twice")


def check_hipdnn_bundle(build, tmp, check):
    # Test kernels with hipDNN sections whose std imports nest (std.block.gemm imports further std modules).
    for name in ("rownorm", "gemm_blocks"):
        src = os.path.join(ROOT, "tests", "kernels", name, name + ".jitkcd.json")
        out = os.path.join(tmp, "hb_" + name)
        j, _ = jitkc(build, "hipdnn", src, "-o", out)
        mods = j.get("modules") or []
        files = [
            os.path.join(
                out, "jitkc_modules", *m.split(".")[:-1], m.split(".")[-1] + ".lua"
            )
            for m in mods
        ]
        check(
            "bundle %s: modules copied" % name,
            j.get("ok") is True and len(mods) > 0 and all(map(os.path.isfile, files)),
            json.dumps(j)[:300],
        )
        copy = os.path.join(out, name + ".jitkcd.json")
        check(
            "bundle %s: descriptor byte-identical" % name,
            os.path.isfile(copy) and open(copy, "rb").read() == open(src, "rb").read(),
        )

        def key(desc, tag, *extra):
            r, _ = jitkc(
                build,
                "compile",
                desc,
                "--target",
                "gfx1151",
                "-o",
                os.path.join(tmp, "hbk_" + name + tag),
                *extra
            )
            meta = os.path.join(tmp, "hbk_" + name + tag + ".json")
            paths = (
                [m["path"] for m in json.load(open(meta)).get("modules", [])]
                if r.get("ok")
                else []
            )
            return r, paths

        r0, _ = key(src, "src")
        r1, p1 = key(copy, "bundle", "--std-dir", "/nonexistent")
        check(
            "bundle %s: compiles w/o std dir" % name,
            r1.get("ok") is True,
            json.dumps(r1)[:300],
        )
        check(
            "bundle %s: same key" % name,
            r0.get("key") is not None and r0.get("key") == r1.get("key"),
            "%s %s" % (r0.get("key"), r1.get("key")),
        )
        check(
            "bundle %s: modules from bundle" % name,
            len(p1) > 0 and all(os.sep + "jitkc_modules" + os.sep in p for p in p1),
            json.dumps(p1)[:300],
        )
        # The bundle records each module's digest (jitkc_modules/digests.json): its modules win over the std
        # compiled into the compiler and are used only with that digest; an edited copy fails closed.
        check(
            "bundle %s: digests written" % name,
            os.path.isfile(os.path.join(out, "jitkc_modules", "digests.json")),
        )
        if files:
            with open(files[0], "a", newline="\n") as f:
                f.write("-- edited bundle copy\n")
        r2, p2 = key(copy, "edited")
        check(
            "bundle %s: edited bundle fails closed" % name,
            r2.get("ok") is False
            and "does not have the digest" in r2.get("diagnostic", ""),
            json.dumps(r2)[:300],
        )


def check_hipdnn_auxiliaries(build, tmp, check, expect):
    kernels = os.path.join(ROOT, "tests", "kernels")
    base = os.path.join(tmp, "aux_case")
    shutil.copytree(os.path.join(kernels, "rownorm"), os.path.join(base, "rownorm"))
    shutil.copytree(
        os.path.join(kernels, "gemm_blocks"), os.path.join(base, "gemm_blocks")
    )
    main_desc = os.path.join(base, "rownorm", "rownorm.jitkcd.json")
    pristine = open(main_desc).read()

    def run(auxiliaries, out):
        desc = json.loads(pristine)
        if auxiliaries is not None:
            desc["hipdnn"]["auxiliaries"] = auxiliaries
        json.dump(desc, open(main_desc, "w", newline="\n"), indent=2)
        return jitkc(build, "hipdnn", main_desc, "-o", os.path.join(base, out))[0]

    aux_path = "../gemm_blocks/gemm_blocks.jitkcd.json"
    j = run([aux_path], "out")
    out = os.path.join(base, "out")
    bundle = os.path.join(out, "jitkc_aux", "gemm_blocks")
    copy = os.path.join(bundle, "gemm_blocks.jitkcd.json")
    src = os.path.join(base, "gemm_blocks", "gemm_blocks.jitkcd.json")
    check(
        "aux: bundle written",
        j.get("ok") is True
        and os.path.isfile(copy)
        and open(copy, "rb").read() == open(src, "rb").read()
        and os.path.isfile(os.path.join(bundle, "gemm_blocks.jitkc"))
        and os.path.isfile(os.path.join(bundle, "jitkc_modules", "digests.json")),
        json.dumps(j)[:300],
    )
    kmd = json.load(open(os.path.join(out, "rownorm.kmd.json")))
    kdp = json.load(open(os.path.join(out, "rownorm.kdp.json")))
    want = json.dumps(
        {"gemm_blocks": "jitkc_aux/gemm_blocks/gemm_blocks.jitkcd.json"},
        separators=(",", ":"),
    )
    check(
        "aux: KMD field and every UKD names it",
        any(f.get("name") == "jitkc_auxiliaries" for f in kmd.get("fields", []))
        and kdp.get("kernelDescriptors")
        and all(
            u.get("metadata", {}).get("jitkc_auxiliaries") == want
            for u in kdp["kernelDescriptors"]
        ),
        json.dumps(kdp.get("kernelDescriptors", [{}])[0])[:300],
    )
    r0, _ = jitkc(
        build,
        "compile",
        src,
        "--target",
        "gfx1151",
        "-o",
        os.path.join(tmp, "auxk_src"),
    )
    r1, _ = jitkc(
        build,
        "compile",
        copy,
        "--target",
        "gfx1151",
        "--std-dir",
        "/nonexistent",
        "-o",
        os.path.join(tmp, "auxk_bundle"),
    )
    check(
        "aux: bundled copy compiles, same key",
        r1.get("ok") is True
        and r0.get("key") is not None
        and r0.get("key") == r1.get("key"),
        "%s %s" % (json.dumps(r0)[:150], json.dumps(r1)[:150]),
    )
    # An output an earlier jitkc wrote, with the bundles in <out>/aux/ (a reserved name on Windows): a rerun
    # removes the files its manifest lists there and keeps anything else.
    manifest_path = os.path.join(out, "rownorm.manifest.json")
    manifest = json.load(open(manifest_path))
    shutil.move(os.path.join(out, "jitkc_aux"), os.path.join(out, "aux"))
    manifest["files"] = [
        "aux/" + f[len("jitkc_aux/") :] if f.startswith("jitkc_aux/") else f
        for f in manifest["files"]
    ]
    json.dump(manifest, open(manifest_path, "w", newline="\n"), indent=2)
    unlisted = os.path.join(out, "aux", "notes.txt")
    open(unlisted, "w").write("not jitkc's\n")
    j = run([aux_path], "out")
    check(
        "aux: legacy aux/ bundle removed",
        j.get("ok") is True
        and os.path.isfile(copy)
        and not os.path.exists(os.path.join(out, "aux", "gemm_blocks"))
        and sorted(os.listdir(os.path.join(out, "aux"))) == ["notes.txt"],
        json.dumps(j)[:300],
    )
    os.remove(unlisted)
    j = run(None, "out")
    kdp = json.load(open(os.path.join(out, "rownorm.kdp.json")))
    check(
        "aux: dropped auxiliaries removed",
        j.get("ok") is True
        and not os.path.exists(os.path.join(out, "jitkc_aux"))
        and all(
            "jitkc_auxiliaries" not in u.get("metadata", {})
            for u in kdp["kernelDescriptors"]
        ),
    )
    expect("aux: not an array", run(aux_path, "bad1"), False, None, "must be an array")
    expect(
        "aux: missing descriptor",
        run(["../nope.jitkcd.json"], "bad2"),
        False,
        None,
        "no descriptor",
    )
    expect(
        "aux: named twice",
        run([aux_path, aux_path], "bad3"),
        False,
        None,
        "two auxiliaries",
    )
    expect(
        "aux: own name",
        run(["rownorm.jitkcd.json"], "bad4"),
        False,
        None,
        "this descriptor's name",
    )
    check_hipdnn_portable_names(build, base, run, src, check, expect)
    open(main_desc, "w", newline="\n").write(pristine)


def check_hipdnn_portable_names(build, base, run, aux_src, check, expect):
    """Every name jitkc hipdnn derives from its inputs must be one Windows opens (core/portable_path.h):
    a reserved device name, a trailing dot or space, a forbidden character or a case-only clash is refused
    with a diagnostic before anything is written."""
    aux_dir = os.path.dirname(aux_src)
    aux_desc = json.load(open(aux_src))
    aux_kernel = open(os.path.join(aux_dir, "gemm_blocks.jitkc")).read()

    def aux_named(name, file=None):
        """An auxiliary descriptor and kernel file named `name`; returns its path from the main one."""
        n = len(os.listdir(aux_dir))
        file = file or "named_%d.jitkcd.json" % n
        kfile = "named_%d.jitkc" % n
        open(os.path.join(aux_dir, kfile), "w", newline="\n").write(
            aux_kernel.replace("kernel: gemm_blocks", "kernel: " + name, 1)
        )
        d = dict(aux_desc, name=name, kernel=kfile)
        json.dump(d, open(os.path.join(aux_dir, file), "w", newline="\n"))
        return "../gemm_blocks/" + file

    def wrote_nothing(out):
        return not os.path.exists(out) or not os.listdir(out)

    reserved = "reserved Windows device name"
    for i, (label, name, needle) in enumerate(
        (
            ("aux", "aux", reserved),
            ("con.x", "con.x", reserved),
            ("COM1", "COM1", reserved),
            ("lpt superscript", "lpt¹", reserved),
            ("trailing dot", "gemm.", "ends in a dot"),
            ("trailing space", "gemm ", "ends in a space"),
            ("colon", "a:b", "holds ':'"),
            ("control char", "a\tb", "control character"),
        )
    ):
        out = os.path.join(base, "port%d" % i)
        expect(
            "aux portable: %s refused" % label,
            run([aux_named(name)], "port%d" % i),
            False,
            None,
            "cannot name an output folder",
            needle,
        )
        check("aux portable: %s writes nothing" % label, wrote_nothing(out))
    out = os.path.join(base, "port_case")
    expect(
        "aux portable: case-only clash refused",
        run([aux_named("Gemm"), aux_named("gemm")], "port_case"),
        False,
        None,
        "differ only in case",
        "jitkc_aux/Gemm",
        "jitkc_aux/gemm",
    )
    check("aux portable: case-only clash writes nothing", wrote_nothing(out))
    out = os.path.join(base, "port_file")
    expect(
        "aux portable: aux descriptor file name",
        run([aux_named("fine", "nul.jitkcd.json")], "port_file"),
        False,
        None,
        "jitkc_aux/fine/nul.jitkcd.json",
        reserved,
    )
    check("aux portable: aux descriptor file name writes nothing", wrote_nothing(out))
    j = run([aux_named("gemm_ok")], "port_ok")
    check(
        "aux portable: plain name accepted",
        j.get("ok") is True
        and os.path.isdir(os.path.join(base, "port_ok", "jitkc_aux", "gemm_ok")),
        json.dumps(j)[:300],
    )

    # The main descriptor's name and its modules' bundle paths.
    main = os.path.join(base, "portmain")
    shutil.copytree(os.path.join(ROOT, "tests", "kernels", "rownorm"), main)
    desc = json.load(open(os.path.join(main, "rownorm.jitkcd.json")))
    kernel = open(os.path.join(main, "rownorm.jitkc")).read()

    def renamed(name):
        open(os.path.join(main, "renamed.jitkc"), "w", newline="\n").write(
            kernel.replace("kernel: rownorm", "kernel: " + name, 1)
        )
        path = os.path.join(main, "renamed.jitkcd.json")
        json.dump(
            dict(desc, name=name, kernel="renamed.jitkc"),
            open(path, "w", newline="\n"),
        )
        return path

    for label, name, needle in (
        ("name aux", "AUX", reserved),
        ("name prn.x", "prn.x", reserved),
        ("name trailing dot", "rownorm.", "ends in a dot"),
    ):
        path = renamed(name)
        out = os.path.join(base, "portmain_out")
        expect(
            "hipdnn portable: %s refused" % label,
            jitkc(build, "hipdnn", path, "-o", out)[0],
            False,
            None,
            "cannot name the output files",
            needle,
        )
        check("hipdnn portable: %s writes nothing" % label, wrote_nothing(out))
    os.makedirs(os.path.join(main, "pmods"))
    open(os.path.join(main, "pmods", "nul.lua"), "w").write("return {}\n")
    open(os.path.join(main, "rownorm.jitkc"), "w", newline="\n").write(
        kernel.replace(
            "code:\n", 'code:\n  local unused = jitkc.import("pmods.nul")\n', 1
        )
    )
    path = os.path.join(main, "rownorm.jitkcd.json")
    json.dump(dict(desc, module_paths=["."]), open(path, "w", newline="\n"))
    out = os.path.join(base, "portmod_out")
    expect(
        "hipdnn portable: module path refused",
        jitkc(build, "hipdnn", path, "-o", out)[0],
        False,
        None,
        "jitkc_modules/pmods/nul.lua",
        reserved,
    )
    check("hipdnn portable: module path writes nothing", wrote_nothing(out))
    # compile without -o names its files after the kernel.
    path = renamed("Aux")
    cwd = os.path.join(base, "portcompile")
    os.makedirs(cwd)
    p = subprocess.run(
        [jitkc_ctypes.jitkc_path(build), "compile", path, "--target", "gfx1151"],
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    j = json.loads(p.stdout) if p.stdout.strip().startswith("{") else {}
    expect(
        "compile portable: derived name refused",
        j,
        False,
        None,
        "cannot name the output files",
        reserved,
        "pass -o",
    )
    check("compile portable: derived name writes nothing", os.listdir(cwd) == [])


# Names Windows cannot open (core/portable_path.h), for the scan of every tree the checks generate.
_RESERVED = re.compile(
    r"^(con|prn|aux|nul|conin\$|conout\$|com[0-9¹²³]|lpt[0-9¹²³]) *(\..*)?$", re.I
)


def check_portable_tree(tmp, check):
    """Every file and folder the checks generated under tmp, except the inputs the portability cases planted
    on purpose, has a name Windows opens."""
    bad = []
    for root, dirs, files in os.walk(tmp):
        for n in dirs + files:
            rel = os.path.relpath(os.path.join(root, n), tmp)
            planted = rel.startswith(
                os.path.join("aux_case", "gemm_blocks")
            ) or rel.startswith(os.path.join("aux_case", "portmain"))
            if planted:
                continue
            if (
                _RESERVED.match(n)
                or n.endswith((".", " "))
                or any(c in '<>:"|?*\\' or ord(c) < 0x20 for c in n)
            ):
                bad.append(rel)
    check("generated trees: portable names", not bad, ", ".join(bad[:5]))


def check_language(build, tmp, check, expect):
    """`language: jkl` compiles; `language: lua` and any other language are rejected with a diagnostic."""
    src = os.path.join(ROOT, "tests", "kernels", "vadd")
    kernel = open(os.path.join(src, "vadd.jitkc")).read()
    for lang, ok, needle in (
        ("jkl", True, None),
        ("lua", False, "write 'language: jkl'"),
        ("python", False, "is not supported (jkl only)"),
    ):
        d = os.path.join(tmp, "lang-" + lang)
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(src, "vadd.jitkcd.json"), d)
        open(os.path.join(d, "vadd.jitkc"), "w", newline="\n").write(
            kernel.replace("language: jkl", "language: " + lang)
        )
        j, _ = jitkc(
            build,
            "compile",
            os.path.join(d, "vadd.jitkcd.json"),
            "--target",
            "gfx1151",
            "-o",
            os.path.join(d, "out"),
        )
        if ok:
            check("language: jkl compiles", j.get("ok") is True, json.dumps(j)[:300])
        else:
            expect("language: %s rejected" % lang, j, False, None, needle)


def check_line_endings(build, tmp, check, expect):
    """A CRLF copy of mod.jitkc, its modules and its descriptor compiles like the LF original."""
    src = HERE
    copies = {}
    for eol in ("lf", "crlf"):
        d = os.path.join(tmp, "eol-" + eol)
        shutil.copytree(
            os.path.join(src, "modules"), os.path.join(d, "modules"), dirs_exist_ok=True
        )
        for f in ("mod.jitkcd.json", "mod.jitkc"):
            shutil.copy(os.path.join(src, f), d)
        if eol == "crlf":
            for root, _, files in os.walk(d):
                for f in files:
                    if f.endswith((".jitkc", ".lua", ".json")) or f == "VERSION":
                        p = os.path.join(root, f)
                        data = open(p, "rb").read().replace(b"\r\n", b"\n")
                        open(p, "wb").write(data.replace(b"\n", b"\r\n"))
        copies[eol] = d
    crlf_kernel = open(os.path.join(copies["crlf"], "mod.jitkc"), "rb").read()
    check("crlf: the copy has CRLF", b"\r\n" in crlf_kernel)

    def compile_ok(eol):
        out = os.path.join(copies[eol], "out")
        j, _ = jitkc(
            build,
            "compile",
            os.path.join(copies[eol], "mod.jitkcd.json"),
            "--target",
            "gfx1151",
            "--knob",
            "case=ok",
            "-o",
            out,
        )
        if j.get("ok") is not True:
            return j, None, None
        meta = json.load(open(out + ".json"))
        return j, meta, open(out + ".co", "rb").read()

    jl, ml, col = compile_ok("lf")
    jc, mc, coc = compile_ok("crlf")
    check("crlf: compiles", jc.get("ok") is True, json.dumps(jc)[:300])
    check(
        "crlf: same key as LF",
        ml is not None and mc is not None and ml.get("key") == mc.get("key"),
        "%s vs %s" % ((ml or {}).get("key"), (mc or {}).get("key")),
    )
    check("crlf: same code object as LF", col is not None and col == coc)
    check(
        "crlf: same module digests as LF",
        ml is not None
        and mc is not None
        and [m["digest"] for m in ml.get("modules", [])]
        == [m["digest"] for m in mc.get("modules", [])],
    )
    j, _ = jitkc(
        build,
        "compile",
        os.path.join(copies["crlf"], "mod.jitkcd.json"),
        "--target",
        "gfx1151",
        "--knob",
        "case=err",
        "-o",
        os.path.join(copies["crlf"], "err"),
    )
    expect(
        "crlf: diagnostics name the same lines",
        j,
        False,
        "kernel generation failed",
        "diagmod/good.lua:7:",
        "mod.jitkc:14",
    )
    # A blank header line ("\r" alone before the fix) is the case jitkc_knob_walk's generated kw_huge.jitkc
    # hit on Windows: "kernel file line 3: expected 'key: value' or 'code:'".
    kw = os.path.join(ROOT, "tests", "robust", "knob_walk")
    keys = {}
    for eol in ("lf", "crlf"):
        d = os.path.join(tmp, "eol-kw-" + eol)
        os.makedirs(d, exist_ok=True)
        for f in ("kw_big.jitkcd.json", "kw_big.jitkc"):
            data = open(os.path.join(kw, f), "rb").read()
            if eol == "crlf":
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            open(os.path.join(d, f), "wb").write(data)
        j, _ = jitkc(
            build,
            "compile",
            os.path.join(d, "kw_big.jitkcd.json"),
            "--target",
            "gfx942",
            "--knob",
            "k0=9",  # kw_big's constraints: an MFMA target and k0 == 9
            "-o",
            os.path.join(d, "out"),
        )
        check(
            "crlf: blank header line (%s)" % eol,
            j.get("ok") is True,
            json.dumps(j)[:300],
        )
        if j.get("ok") is True:
            keys[eol] = json.load(open(os.path.join(d, "out.json"))).get("key")
    check(
        "crlf: blank header line, same key",
        len(keys) == 2 and keys["lf"] == keys["crlf"],
        json.dumps(keys),
    )


def check_launch_lds(build, tmp, check):
    """Dynamic LDS that depends on a param can only be checked at launch: jitkcArtifactLaunchDims."""
    lib = ctypes.CDLL(jitkc_ctypes.library_path(build))
    P = ctypes.c_void_p
    lib.jitkcDiagMessage.restype = ctypes.c_char_p
    lib.jitkcDiagMessage.argtypes = [P]
    lib.jitkcContextCreate.argtypes = [P, ctypes.POINTER(P)]
    lib.jitkcKernelLoadFile.argtypes = [
        P,
        ctypes.c_char_p,
        ctypes.POINTER(P),
        ctypes.POINTER(P),
    ]
    lib.jitkcKnobsCreate.argtypes = [P, ctypes.POINTER(P)]
    lib.jitkcKnobsSetEnum.argtypes = [
        P,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(P),
    ]
    lib.jitkcCompile.argtypes = [
        P,
        P,
        P,
        ctypes.c_char_p,
        P,
        ctypes.POINTER(P),
        ctypes.POINTER(P),
    ]
    lib.jitkcArgsCreate.argtypes = [ctypes.POINTER(P)]
    lib.jitkcArgsSetInt.argtypes = [P, ctypes.c_char_p, ctypes.c_int64]
    U3 = ctypes.c_uint32 * 3
    lib.jitkcArtifactLaunchDims.argtypes = [
        P,
        P,
        U3,
        U3,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(P),
    ]

    class CtxOpts(ctypes.Structure):
        _fields_ = [
            ("structSize", ctypes.c_size_t),
            ("stdDir", ctypes.c_char_p),
        ]  # a prefix of the struct

    opts = CtxOpts(ctypes.sizeof(CtxOpts), None)
    ctx, k, kn, art, args, diag = P(), P(), P(), P(), P(), P()
    lib.jitkcContextCreate(ctypes.byref(opts), ctypes.byref(ctx))
    st = lib.jitkcKernelLoadFile(
        ctx, DESC_DYN.encode(), ctypes.byref(k), ctypes.byref(diag)
    )
    lib.jitkcKnobsCreate(k, ctypes.byref(kn))
    lib.jitkcKnobsSetEnum(kn, b"case", b"lds_small", None)
    st = st or lib.jitkcCompile(
        ctx, k, kn, b"gfx1151", None, ctypes.byref(art), ctypes.byref(diag)
    )
    check(
        "lds: param-dependent compiles",
        st == 0,
        lib.jitkcDiagMessage(diag).decode() if st and diag else str(st),
    )
    if st:
        return
    grid, block, dyn = U3(), U3(), ctypes.c_uint32()
    for lds_n, want in (
        (1024, 0),
        (16384, 3),
    ):  # 256 + 4096 fits; 256 + 65536 does not (3 = UNSUPPORTED)
        lib.jitkcArgsCreate(ctypes.byref(args))
        lib.jitkcArgsSetInt(args, b"lds_n", lds_n)
        diag = P()
        st = lib.jitkcArtifactLaunchDims(
            art, args, grid, block, ctypes.byref(dyn), ctypes.byref(diag)
        )
        msg = lib.jitkcDiagMessage(diag).decode() if diag else ""
        check(
            "lds: launch lds_n=%d -> status %d" % (lds_n, want),
            st == want and (want == 0 or "resource limit: LDS" in msg),
            "status %d: %s" % (st, msg),
        )


if __name__ == "__main__":
    sys.exit(main())
