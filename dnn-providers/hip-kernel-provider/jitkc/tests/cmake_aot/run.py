#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Proves jitkc_add_aot_catalog (cmake/Jitkc.cmake) and the `jitkc hipdnn --aot` contract (docs/cli.md):

- build, rebuild (no-op), touch one kernel, rebuild (only it reruns), an edit saved while jitkc runs is not lost,
  editing a descriptor, a catalog file or an imported module reruns only its catalog (depfile coverage), a knob
  domain change removes the stale objects, deleting an output tree reruns only its catalog, and the outputs are
  byte-identical across a clean rebuild;
- the emitted JSON: per-arch KDPs of hsaco UKDs with jitkc_artifact / jitkc_descriptor (rownorm), the JIT KDP of
  --aot-select defaults (vadd), the KMD fields, the bundle, the external manifest and its object sha256 map, no
  build path in any descriptor; AOT_SELECT none (vaddjit): one JIT KDP of every vector, the bundle, no object,
  and the configure errors for AOT_SELECT none with VERIFY or ARTIFACT_FIELDS;
- the jitkc_aot_verify_* ctests pass; --verify-only passes on fresh output, writes nothing, and fails on a
  tampered object, a stray object, metadata that is not a subset of artifact.knobs, an input changed with the
  object unchanged, a bundled module removed, and two UKDs of one KDP with the same metadata tuple;
- a JIT UKD's kernel_source is exactly {"kind": "jitkc", "descriptor": ...} (the plugin SDK has no `knobs`
  field), --emit-knobs is not an option, and --verify-only fails on a JIT UKD that carries kernel_source.knobs
  and on a JIT UKD whose metadata names no knob or gives a knob a value of another type;
- a generic target: its objects and artifacts name the generic target, its hsaco UKDs list the members, its JIT
  UKDs are in a JIT KDP of their own whose `arch` lists the members and whose UKDs carry jitkc_target (the generic
  target), the KMD declares jitkc_target (matcher-only) only then, the output verifies, and --verify-only refuses a
  generic JIT UKD without jitkc_target;
- the CLI rejections: hipdnn.metadata_knobs with artifact fields, a
  jitkc_* knob, --aot-select defaults on a catalog descriptor whose catalog is not all defaults, two catalog
  variants that differ only in a knob left out of hipdnn.metadata_knobs (AOT and JIT), --manifest inside -o,
  a bad --aot-select, AOT flags without --aot.

  run.py <jitkc> [scratch dir] [--ninja PATH]

Linux and Windows (needs cmake and Ninja on PATH, or --ninja).

Build systems order files by mtime, and the wall clock need not be monotonic: a WSL2 VM under NTP steps it back
by a second or more every half minute, so "sleep 1; touch" can stamp an edit older than the build it follows, and
files copied just before a build can look newer than it. So the test sets every mtime that decides an outcome
itself, relative to the files the build wrote, never to "now".
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
OLD = 946684800  # 2000-01-01: the sources predate any build


def fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def set_mtime_tree(root, t):
    for r, _, names in os.walk(root):
        for n in names:
            os.utime(os.path.join(r, n), (t, t))


def edit_after_build(f, *dirs):
    """Gives f an mtime later than every file under dirs (Ninja's log and lock files, the outputs): an edit saved
    after that build, whatever the clock did since."""
    newest = max(
        os.lstat(os.path.join(r, n)).st_mtime_ns
        for d in dirs
        for r, _, ns in os.walk(d)
        for n in ns
    )
    t = newest + 1
    os.utime(f, ns=(t, t))
    if (
        os.stat(f).st_mtime_ns <= newest
    ):  # coarse timestamps: the next whole second that is newer
        t = (newest // 10**9 + 1) * 10**9
        os.utime(f, ns=(t, t))


# jitkc for build/, through a wrapper: when <W>/edit-during-run names this run's descriptor, it changes that kernel
# file and stamps the change halfway through the run (on the filesystem's clock, timed with the monotonic clock):
# an edit saved while jitkc compiles. The next build must rerun the rule.
WRAPPER = r"""#!/usr/bin/env python3
import os, subprocess, sys, tempfile, time
W, JITKC = {w!r}, {jitkc!r}
fd, probe = tempfile.mkstemp(dir=W)
os.close(fd)
t0 = os.lstat(probe).st_mtime_ns
os.unlink(probe)
m0 = time.monotonic_ns()
rc = subprocess.call([JITKC] + sys.argv[1:])
half = (time.monotonic_ns() - m0) // 2
trigger = os.path.join(W, "edit-during-run")
if rc == 0 and os.path.exists(trigger):
    desc, kfile = open(trigger).read().split("\n")[:2]
    if os.path.normcase(os.path.abspath(desc)) == os.path.normcase(os.path.abspath(sys.argv[2])):
        os.unlink(trigger)
        text = open(kfile, newline="").read()
        open(kfile, "w", newline="").write("# edited while jitkc ran\n" + text)
        os.utime(kfile, ns=(t0 + half, t0 + half))
sys.exit(rc)
"""


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        print(p.stdout + p.stderr)
        fail("command failed: " + " ".join(cmd))
    return p.stdout


def jitkc_json(jitkc, *args):
    """Runs jitkc; returns (exit code, its JSON report)."""
    p = subprocess.run([jitkc, *args], capture_output=True, text=True)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, {"ok": None, "diagnostic": (p.stdout + p.stderr)[:400]}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


GFX11_GENERIC = [
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
]


def check_no_build_paths(d, W):
    """No descriptor under d names a path of this build (artifact metadata drops modules[].path)."""
    needles = {W, os.path.realpath(W), json.dumps(W)[1:-1]}
    for r, _, names in os.walk(d):
        for n in names:
            if n.endswith(".json"):
                text = open(os.path.join(r, n), encoding="utf-8").read()
                for s in needles:
                    if s in text:
                        fail("%s names the build path %s" % (n, s))


def check_rownorm(build, K, W):
    """--aot-select all with artifact fields: per-arch KDPs only, every UKD carrying jitkc_artifact."""
    rn = os.path.join(build, "aot", "rownorm")
    manifest = os.path.join(build, "stamps", "rownorm.manifest.json")
    if os.path.exists(os.path.join(rn, "rownorm.manifest.json")):
        fail("rownorm: manifest written into the descriptor tree")
    man = load(manifest)
    kmd = load(os.path.join(rn, "rownorm.kmd.json"))
    fields = {f["name"]: f for f in kmd["fields"]}
    for f in ("jitkc_artifact", "jitkc_descriptor"):
        if fields.get(f) != {"name": f, "type": "string", "default_value": ""}:
            fail("rownorm: KMD field %s is %s" % (f, fields.get(f)))
    if (
        kmd["fields"][-2]["name"] != "jitkc_artifact"
        or kmd["fields"][-1]["name"] != "jitkc_descriptor"
    ):
        fail("rownorm: the jitkc_* fields are not the KMD's last two")
    ued = load(os.path.join(rn, "rownorm.ued.json"))
    if any(k.startswith("jitkc_") for k in ued["knobs"]):
        fail("rownorm: UED knobs list a jitkc_* field")
    if os.path.exists(os.path.join(rn, "rownorm.kdp.json")):
        fail("rownorm: --aot-select all wrote a JIT KDP")
    objects = sorted(n for n in os.listdir(rn) if n.endswith(".co"))
    if sorted(man.get("objects", {})) != objects:
        fail(
            "rownorm: manifest objects %s != %s"
            % (sorted(man.get("objects", {})), objects)
        )
    for n in objects:
        if man["objects"][n] != sha256(os.path.join(rn, n)):
            fail("rownorm: manifest sha256 of %s is not the object's" % n)
    for arch in ("gfx1151", "gfx942"):
        kdp = load(os.path.join(rn, "rownorm.%s.kdp.json" % arch))
        if kdp["arch"] != [arch] or kdp["name"] != "test:rownorm (%s)" % arch:
            fail("rownorm %s: KDP arch/name %s %s" % (arch, kdp["arch"], kdp["name"]))
        consumer = kdp["provenance"]["specialization_contract"]["consumers"][0]
        if consumer["metadata_fields"] != [] or not {
            "jitkc_artifact",
            "jitkc_descriptor",
        } <= set(consumer["matcher_only_fields"]):
            fail("rownorm %s: specialization contract %s" % (arch, consumer))
        if (
            "jitkc_target" in fields
            or "jitkc_target" in consumer["matcher_only_fields"]
        ):
            fail("rownorm %s: jitkc_target declared with no generic target" % arch)
        ukds = kdp["kernelDescriptors"]
        # 3 dtypes x 5 blocks x 4 vecs, less f32 at vec 8.
        if len(ukds) != 55:
            fail("rownorm %s: %d AOT UKDs, expected 55" % (arch, len(ukds)))
        for u in ukds:
            ks, meta = u["kernel_source"], u["metadata"]
            if ks["kind"] != "hsaco" or u["arch"] != [arch]:
                fail(
                    "rownorm %s %s: kernel_source %s arch %s"
                    % (arch, u["name"], ks, u["arch"])
                )
            if meta.get("jitkc_descriptor") != "rownorm.jitkcd.json":
                fail(
                    "rownorm %s %s: jitkc_descriptor %s"
                    % (arch, u["name"], meta.get("jitkc_descriptor"))
                )
            text = meta.get("jitkc_artifact", "")
            if not isinstance(text, str) or not text or "\n" in text:
                fail(
                    "rownorm %s %s: jitkc_artifact is not compact JSON text"
                    % (arch, u["name"])
                )
            pairs = json.loads(text, object_pairs_hook=lambda p: p)
            keys = [k for k, _ in pairs]
            if keys != sorted(keys):
                fail(
                    "rownorm %s %s: jitkc_artifact keys are not sorted"
                    % (arch, u["name"])
                )
            art = json.loads(text)
            if art.get("schema") != "jitkc.artifact/v0" or art.get("target") != arch:
                fail(
                    "rownorm %s %s: artifact schema/target %s %s"
                    % (arch, u["name"], art.get("schema"), art.get("target"))
                )
            if art.get("symbol") != ks["symbol"] or ks[
                "file"
            ] != "rownorm-%s.co" % art.get("key"):
                fail(
                    "rownorm %s %s: artifact symbol/key do not match kernel_source"
                    % (arch, u["name"])
                )
            if any("path" in m for m in art.get("modules", [])):
                fail("rownorm %s %s: artifact modules keep a path" % (arch, u["name"]))
            knobs = {k: v for k, v in meta.items() if not k.startswith("jitkc_")}
            if any(art["knobs"].get(k) != v for k, v in knobs.items()):
                fail(
                    "rownorm %s %s: metadata %s not in artifact knobs %s"
                    % (arch, u["name"], knobs, art["knobs"])
                )
            if not os.path.isfile(os.path.join(rn, ks["file"])):
                fail("rownorm %s %s: %s missing" % (arch, u["name"], ks["file"]))
    # The bundle: byte-identical descriptor, kernel file, every listed module.
    src = os.path.join(K, "rownorm", "rownorm.jitkcd.json")
    if (
        open(os.path.join(rn, "rownorm.jitkcd.json"), "rb").read()
        != open(src, "rb").read()
    ):
        fail("rownorm: bundled descriptor differs from the source")
    if not os.path.isfile(os.path.join(rn, "rownorm.jitkc")):
        fail("rownorm: bundled kernel file missing")
    digests = load(os.path.join(rn, "jitkc_modules", "digests.json"))
    if not digests["modules"]:
        fail("rownorm: digests.json lists no module (rownorm imports std)")
    for m in digests["modules"]:
        parts = m.split(".")
        if not os.path.isfile(
            os.path.join(rn, "jitkc_modules", *parts[:-1], parts[-1] + ".lua")
        ):
            fail("rownorm: module %s not bundled" % m)
    check_no_build_paths(rn, W)
    print(
        "rownorm: 2 x 55 AOT UKDs with artifact fields, %d objects, bundle of %d modules"
        % (len(objects), len(digests["modules"]))
    )


def check_vadd(build, W):
    """--aot-select defaults without artifact fields: one AOT vector per dtype per arch, the rest JIT."""
    vd = os.path.join(build, "aot", "vadd")
    man = load(os.path.join(build, "stamps", "vadd.manifest.json"))
    kmd = load(os.path.join(vd, "vadd.kmd.json"))
    # A generic target among the targets: the KMD declares jitkc_target, matcher-only, and no other jitkc_* field.
    jitkc_fields = [f for f in kmd["fields"] if f["name"].startswith("jitkc_")]
    if jitkc_fields != [
        {"name": "jitkc_target", "type": "string", "default_value": ""}
    ]:
        fail("vadd: --no-artifact-fields KMD jitkc_* fields %s" % jitkc_fields)
    ued = load(os.path.join(vd, "vadd.ued.json"))
    if any(k.startswith("jitkc_") for k in ued["knobs"]):
        fail("vadd: UED knobs list a jitkc_* field")
    aot = set()
    for arch, members in (("gfx1151", ["gfx1151"]), ("gfx11-generic", GFX11_GENERIC)):
        kdp = load(os.path.join(vd, "vadd.%s.kdp.json" % arch))
        if kdp["arch"] != members:
            fail("vadd %s: KDP arch %s" % (arch, kdp["arch"]))
        ukds = kdp["kernelDescriptors"]
        if sorted(u["metadata"]["dtype"] for u in ukds) != ["bf16", "f16", "f32"]:
            fail("vadd %s: AOT dtypes %s" % (arch, [u["metadata"] for u in ukds]))
        for u in ukds:
            if u["metadata"] != {"dtype": u["metadata"]["dtype"], "block": 256}:
                fail(
                    "vadd %s %s: metadata %s (defaults pins block=256, no jitkc_*)"
                    % (arch, u["name"], u["metadata"])
                )
            if u["kernel_source"]["kind"] != "hsaco" or u["arch"] != members:
                fail("vadd %s %s: %s" % (arch, u["name"], u))
            if man["objects"].get(u["kernel_source"]["file"]) != sha256(
                os.path.join(vd, u["kernel_source"]["file"])
            ):
                fail("vadd %s %s: manifest sha256 mismatch" % (arch, u["name"]))
            aot.add(u["name"])
    # The processor's JIT KDP: no jitkc_target, so a host compiles each entry for the device's processor. The
    # generic target's: its members as `arch`, every entry's jitkc_target the generic target, which a host compiles
    # it for. No JIT KDP names a generic target in `arch`.
    for jit_file, arch, target in (
        ("vadd.kdp.json", ["gfx1151"], None),
        ("vadd.gfx11-generic.jit.kdp.json", GFX11_GENERIC, "gfx11-generic"),
    ):
        jit = load(os.path.join(vd, jit_file))
        if jit["arch"] != arch:
            fail("vadd: %s arch %s" % (jit_file, jit["arch"]))
        if not jit["name"].startswith("jitkc:vadd") or "provenance" not in jit:
            fail("vadd: %s name/provenance %s" % (jit_file, jit["name"]))
        consumer = jit["provenance"]["specialization_contract"]["consumers"][0]
        if "jitkc_target" not in consumer["matcher_only_fields"]:
            fail(
                "vadd: %s: jitkc_target is not matcher-only: %s" % (jit_file, consumer)
            )
        ukds = jit["kernelDescriptors"]
        if len(ukds) != 9:
            fail(
                "vadd: %s: %d JIT UKDs, expected 9 (3 dtypes x 3 non-default blocks)"
                % (jit_file, len(ukds))
            )
        for u in ukds:
            if (
                u["kernel_source"]
                != {"kind": "jitkc", "descriptor": "vadd.jitkcd.json"}
                or "arch" in u
            ):
                fail("vadd JIT %s: %s" % (u["name"], u))
            jitkc_meta = {
                k: v for k, v in u["metadata"].items() if k.startswith("jitkc_")
            }
            if (
                u["metadata"]["block"] == 256
                or jitkc_meta != ({"jitkc_target": target} if target else {})
                or u["name"] in aot
            ):
                fail("vadd JIT %s: metadata %s" % (u["name"], u["metadata"]))
    for f in ("vadd.jitkcd.json", "vadd.jitkc"):
        if not os.path.isfile(os.path.join(vd, f)):
            fail("vadd: JIT KDP written without the bundled %s" % f)
    check_no_build_paths(vd, W)
    print("vadd: 2 x 3 AOT UKDs, 9 JIT UKDs")


def check_vadd_jit(build, W):
    """AOT_SELECT none: `jitkc hipdnn` without --aot, every shipped vector a JIT UKD, nothing compiled."""
    vd = os.path.join(build, "aot", "vaddjit")
    names = sorted(os.listdir(vd))
    if any(n.endswith(".co") for n in names) or any(
        re.match(r"vadd\..+\.kdp\.json$", n) for n in names
    ):
        fail("vaddjit: AOT output in a JIT-only catalog: %s" % names)
    if "vadd.manifest.json" in names:
        fail("vaddjit: manifest inside the descriptor tree")
    man = load(os.path.join(build, "stamps", "vaddjit.manifest.json"))
    if man.get("aot") or man.get("objects"):
        fail("vaddjit: manifest records AOT objects: %s" % man)
    kmd = load(os.path.join(vd, "vadd.kmd.json"))
    if any(f["name"].startswith("jitkc_") for f in kmd["fields"]):
        fail("vaddjit: KMD has jitkc_* fields")
    kdp = load(os.path.join(vd, "vadd.kdp.json"))
    if kdp.get("arch") != ["gfx1151", "gfx942"]:
        fail("vaddjit: JIT KDP arch %r, expected the --arch targets" % kdp.get("arch"))
    ukds = kdp["kernelDescriptors"]
    if len(ukds) != 12:
        fail("vaddjit: %d JIT UKDs, expected 12 (3 dtypes x 4 blocks)" % len(ukds))
    for u in ukds:
        if u["kernel_source"] != {"kind": "jitkc", "descriptor": "vadd.jitkcd.json"}:
            fail("vaddjit %s: %s" % (u["name"], u))
    for f in ("vadd.jitkcd.json", "vadd.jitkc"):
        if not os.path.isfile(os.path.join(vd, f)):
            fail("vaddjit: no bundled %s" % f)
    check_no_build_paths(vd, W)
    print("vaddjit: 12 JIT UKDs, no object")


def check_jit_only_options(W, K, cmake_gen):
    """AOT_SELECT none takes neither VERIFY nor ARTIFACT_FIELDS: each is a configure error."""
    for case, extra in (("verify", "VERIFY"), ("fields", "ARTIFACT_FIELDS OFF")):
        src = os.path.join(W, "jit_options", case)
        os.makedirs(src, exist_ok=True)
        with open(
            os.path.join(src, "CMakeLists.txt"), "w", encoding="utf-8", newline="\n"
        ) as f:
            f.write(
                "cmake_minimum_required(VERSION 3.25)\n"
                "project(jit_options LANGUAGES NONE)\n"
                "include(%s)\n"
                "jitkc_add_aot_catalog(NAME c DESCRIPTOR %s ARCHS gfx1151 OUTPUT_DIR out "
                "AOT_SELECT none %s JITKC jitkc)\n"
                % (
                    os.path.join(B, "cmake", "Jitkc.cmake").replace(os.sep, "/"),
                    os.path.join(K, "vadd", "vadd.jitkcd.json").replace(os.sep, "/"),
                    extra,
                )
            )
        p = subprocess.run(
            ["cmake", "-S", src, "-B", os.path.join(src, "build"), *cmake_gen],
            capture_output=True,
            text=True,
        )
        # CMake wraps a message across lines: compare with the whitespace folded.
        said = " ".join((p.stdout + p.stderr).split())
        if p.returncode == 0 or "takes neither ARTIFACT_FIELDS nor VERIFY" not in said:
            fail(
                "AOT_SELECT none with %s configured:\n%s" % (extra, p.stdout + p.stderr)
            )
    print("AOT_SELECT none: VERIFY and ARTIFACT_FIELDS rejected at configure")


def check_verify(jitkc, build, K, W):
    """--verify-only on copies of the rownorm output: passes fresh (writing nothing), fails on drift."""
    desc = os.path.join(K, "rownorm", "rownorm.jitkcd.json")
    src = os.path.join(build, "aot", "rownorm")
    src_manifest = os.path.join(build, "stamps", "rownorm.manifest.json")
    T = os.path.join(W, "verify")

    def fresh(case):
        d = os.path.join(T, case, "rownorm")
        shutil.rmtree(os.path.join(T, case), ignore_errors=True)
        shutil.copytree(src, d)
        m = os.path.join(T, case, "rownorm.manifest.json")
        shutil.copy(src_manifest, m)
        return d, m

    def verify(d, m):
        return jitkc_json(
            jitkc,
            "hipdnn",
            desc,
            "-o",
            d,
            "--arch",
            "gfx1151,gfx942",
            "--verify-only",
            "--manifest",
            m,
        )

    def expect_fail(case, d, m, needle):
        rc, j = verify(d, m)
        text = "\n".join(j.get("failures") or [j.get("diagnostic", "")])
        if (
            rc == 0
            or j.get("ok") is not False
            or j.get("stage") != "verify"
            or needle not in text
        ):
            fail(
                "verify %s: expected a failure naming '%s', got rc %d %s"
                % (case, needle, rc, json.dumps(j)[:600])
            )
        print("verify %s: fails (%s)" % (case, text.splitlines()[0][:120]))

    d, m = fresh("fresh")
    before = sums(d)
    rc, j = verify(d, m)
    if rc != 0 or j.get("ok") is not True or j.get("verified") is not True:
        fail("verify fresh: %s" % json.dumps(j)[:600])
    if sums(d) != before:
        fail("verify fresh: --verify-only changed the directory")
    print("verify fresh: passes, writes nothing")

    d, m = fresh("tampered")
    co = sorted(n for n in os.listdir(d) if n.endswith(".co"))[0]
    with open(os.path.join(d, co), "ab") as f:
        f.write(b"\0")
    expect_fail("tampered object", d, m, "sha256 of " + co)

    d, m = fresh("stray")
    shutil.copy(os.path.join(d, co), os.path.join(d, "rownorm-" + "0" * 32 + ".co"))
    expect_fail("stray object", d, m, "stray object")

    d, m = fresh("subset")
    kp = os.path.join(d, "rownorm.gfx1151.kdp.json")
    kdp = load(kp)
    meta = kdp["kernelDescriptors"][0]["metadata"]
    meta["block"] = 64 if meta["block"] != 64 else 128
    with open(kp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(kdp, f, indent=2)
    expect_fail("metadata not a subset", d, m, "is not in jitkc_artifact knobs")

    # (a): an input changed after the build while the object stayed: the bundled kernel file now gives another
    # content key than the one in the object's name.
    d, m = fresh("inputs changed")
    kfile = os.path.join(d, "rownorm.jitkc")
    text = open(kfile, newline="").read()
    with open(kfile, "w", newline="") as f:
        f.write("# edited after the build\n" + text)
    expect_fail(
        "inputs changed, object unchanged", d, m, "an input changed since the build"
    )

    # (e): a module digests.json lists is missing from the bundle.
    d, m = fresh("missing module")
    listed = sorted(load(os.path.join(d, "jitkc_modules", "digests.json"))["modules"])
    parts = listed[0].split(".")
    os.remove(os.path.join(d, "jitkc_modules", *parts[:-1], parts[-1] + ".lua"))
    expect_fail("missing module", d, m, "but not bundled")

    # (f): two UKDs of one KDP with the same metadata tuple (a copy of a UKD under another id and name; the
    # artifact fields are not part of the tuple).
    d, m = fresh("duplicate tuple")
    kp = os.path.join(d, "rownorm.gfx1151.kdp.json")
    kdp = load(kp)
    copy = dict(kdp["kernelDescriptors"][0])
    copy["id"] = "00000000-0000-4000-8000-000000000001"
    copy["name"] = copy["name"] + ".copy"
    kdp["kernelDescriptors"].append(copy)
    with open(kp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(kdp, f, indent=2)
    expect_fail("duplicate metadata tuple", d, m, "duplicates the metadata tuple")


def check_jit_kernel_source(jitkc, K, W):
    """vadd: a JIT UKD's kernel_source is exactly {"kind": "jitkc", "descriptor": ...}, as the plugin SDK
    refuses any other key (a `knobs` key among them); --emit-knobs is not an option; and --verify-only fails
    on a JIT UKD that carries kernel_source.knobs."""
    E = os.path.join(W, "jit_source")
    shutil.rmtree(E, ignore_errors=True)
    os.makedirs(E)
    desc = os.path.join(K, "vadd", "vadd.jitkcd.json")

    def check_sources(case, kdp):
        for u in kdp["kernelDescriptors"]:
            if u["kernel_source"] != {
                "kind": "jitkc",
                "descriptor": "vadd.jitkcd.json",
            }:
                fail(
                    "JIT %s %s: kernel_source %s"
                    % (case, u["name"], u["kernel_source"])
                )

    rc, j = jitkc_json(
        jitkc,
        "hipdnn",
        desc,
        "-o",
        os.path.join(E, "knobs"),
        "--arch",
        "gfx1151",
        "--emit-knobs",
    )
    if rc == 0:
        fail("--emit-knobs: accepted (rc 0) %s" % json.dumps(j)[:600])
    print("--emit-knobs: refused (rc %d)" % rc)

    # AOT with a JIT remainder, checked by --verify as it is written.
    out = os.path.join(E, "aot", "vadd")
    man = os.path.join(E, "aot", "vadd.manifest.json")
    layout = ["--arch", "gfx1151", "--aot-select", "defaults", "--no-artifact-fields"]
    rc, j = jitkc_json(
        jitkc,
        "hipdnn",
        desc,
        "-o",
        out,
        "--aot",
        *layout,
        "--manifest",
        man,
        "--verify"
    )
    if rc != 0 or j.get("ok") is not True:
        fail("JIT kernel_source AOT: %s" % json.dumps(j)[:600])
    jit = load(os.path.join(out, "vadd.kdp.json"))
    if not jit["kernelDescriptors"]:
        fail("JIT kernel_source AOT: no JIT remainder")
    check_sources("AOT remainder", jit)
    print(
        "JIT kernel_source: %d UKDs carry kind and descriptor only"
        % len(jit["kernelDescriptors"])
    )

    d = os.path.join(E, "verify_knobs", "vadd")
    shutil.copytree(out, d)
    m = os.path.join(E, "verify_knobs", "vadd.manifest.json")
    shutil.copy(man, m)
    kp = os.path.join(d, "vadd.kdp.json")
    kdp = load(kp)
    kdp["kernelDescriptors"][0]["kernel_source"]["knobs"] = dict(
        kdp["kernelDescriptors"][0]["metadata"]
    )
    with open(kp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(kdp, f, indent=2)
    rc, j = jitkc_json(
        jitkc, "hipdnn", desc, "-o", d, *layout, "--verify-only", "--manifest", m
    )
    text = "\n".join(j.get("failures") or [j.get("diagnostic", "")])
    needle = 'kernel_source is not {"kind": "jitkc"'
    if rc == 0 or j.get("stage") != "verify" or needle not in text:
        fail(
            "verify kernel_source.knobs: expected a failure naming '%s', got rc %d %s"
            % (needle, rc, json.dumps(j)[:600])
        )
    print("verify kernel_source.knobs: fails (%s)" % text.splitlines()[0][:120])

    # (i): a JIT UKD whose metadata names no knob of the descriptor, or gives a knob a value of another type,
    # fails --verify-only (the provider would refuse it at plan build).
    for case, edit, needle in (
        ("undeclared", lambda meta: meta.update(blok=64), "unknown knob 'blok'"),
        ("wrong type", lambda meta: meta.update(block=64.0), "knob 'block'"),
    ):
        d = os.path.join(E, "verify_meta", case.replace(" ", "_"), "vadd")
        shutil.copytree(out, d)
        m = os.path.join(os.path.dirname(d), "vadd.manifest.json")
        shutil.copy(man, m)
        kp = os.path.join(d, "vadd.kdp.json")
        kdp = load(kp)
        edit(kdp["kernelDescriptors"][0]["metadata"])
        with open(kp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(kdp, f, indent=2)
        rc, j = jitkc_json(
            jitkc, "hipdnn", desc, "-o", d, *layout, "--verify-only", "--manifest", m
        )
        text = "\n".join(j.get("failures") or [j.get("diagnostic", "")])
        if (
            rc == 0
            or j.get("stage") != "verify"
            or needle not in text
            or "do not fit the descriptor" not in text
        ):
            fail(
                "verify JIT metadata %s: expected a failure naming '%s', got rc %d %s"
                % (case, needle, rc, json.dumps(j)[:600])
            )
        print("verify JIT metadata %s: fails (%s)" % (case, text.splitlines()[0][:120]))


def check_catalog_filter(jitkc, K, W):
    """hipdnn.catalog walks only its entries' sub-products, and ships exactly the vectors (in the same order,
    with the same outside_catalog count) that filtering the full walk gives: a list, a scalar, an entry naming
    every knob, overlapping entries and a value outside a knob's domain."""
    F = os.path.join(W, "filter")
    shutil.rmtree(F, ignore_errors=True)
    os.makedirs(F)
    src = os.path.join(F, "rownorm")
    shutil.copytree(os.path.join(K, "rownorm"), src)
    desc = os.path.join(src, "rownorm.jitkcd.json")
    d = load(desc)
    rc, schema = jitkc_json(jitkc, "schema", desc)
    if rc != 0:
        fail("catalog filter: schema: %s" % json.dumps(schema)[:400])
    domains = [(k["name"], k["values"]) for k in schema["knobs"]]
    first, second = domains[0], domains[-1]
    entries = [
        {first[0]: first[1][:2]},
        {second[0]: second[1][-1]},
        {n: v[0] for n, v in domains},
        {first[0]: [first[1][0]], second[0]: [second[1][-1], "not-in-the-domain"]},
        {first[0]: "not-in-the-domain"},
    ]
    rc, full = jitkc_json(
        jitkc, "hipdnn", desc, "-o", os.path.join(F, "full"), "--arch", "gfx1151"
    )
    if rc != 0:
        fail("catalog filter: unfiltered hipdnn: %s" % json.dumps(full)[:400])
    d["hipdnn"]["catalog"] = entries
    with open(desc, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=2)
    rc, kept = jitkc_json(
        jitkc, "hipdnn", desc, "-o", os.path.join(F, "kept"), "--arch", "gfx1151"
    )
    if rc != 0:
        fail("catalog filter: hipdnn: %s" % json.dumps(kept)[:400])

    def admitted(kv):
        return any(
            all(kv[n] in (v if isinstance(v, list) else [v]) for n, v in e.items())
            for e in entries
        )

    want = [
        u["name"]
        for u in load(os.path.join(F, "full", "rownorm.kdp.json"))["kernelDescriptors"]
        if admitted(u["metadata"])
    ]
    got = [
        u["name"]
        for u in load(os.path.join(F, "kept", "rownorm.kdp.json"))["kernelDescriptors"]
    ]
    if got != want:
        fail("catalog filter: shipped %s, the filtered full walk %s" % (got, want))
    space = 1
    for _, v in domains:
        space *= len(v)
    in_filter = sum(
        1
        for combo in itertools.product(*[v for _, v in domains])
        if admitted(dict(zip([n for n, _ in domains], combo)))
    )
    if kept.get("outside_catalog") != space - in_filter:
        fail(
            "catalog filter: outside_catalog %s, expected %d"
            % (kept.get("outside_catalog"), space - in_filter)
        )
    print(
        "catalog filter: %d of %d vectors ship, in enumeration order"
        % (len(got), len(want))
    )


def check_generic_artifact_fields(jitkc, K, W):
    """A generic target with artifact fields: each object is compiled for the generic target and its artifact names
    it, so a host runs it on every member without recompiling; its hsaco UKDs list the members; the JIT KDP names
    the generic target; --verify and --verify-only pass."""
    desc = os.path.join(K, "vadd", "vadd.jitkcd.json")
    root = os.path.join(W, "generic")
    shutil.rmtree(root, ignore_errors=True)
    out = os.path.join(root, "vadd")
    layout = [
        "--arch",
        "gfx1151,gfx11-generic",
        "--aot",
        "--aot-select",
        "defaults",
        "--manifest",
        os.path.join(root, "vadd.manifest.json"),
    ]
    rc, j = jitkc_json(jitkc, "hipdnn", desc, "-o", out, *layout, "--verify")
    if rc != 0 or j.get("ok") is not True:
        fail("generic artifact fields: %s" % json.dumps(j)[:600])
    kdp = load(os.path.join(out, "vadd.gfx11-generic.kdp.json"))
    if kdp["arch"] != GFX11_GENERIC or len(kdp["kernelDescriptors"]) != 3:
        fail(
            "generic artifact fields: KDP arch %s, %d UKDs"
            % (kdp["arch"], len(kdp["kernelDescriptors"]))
        )
    for u in kdp["kernelDescriptors"]:
        art = json.loads(u["metadata"]["jitkc_artifact"])
        if art.get("target") != "gfx11-generic" or u["arch"] != GFX11_GENERIC:
            fail(
                "generic artifact fields %s: target %s, arch %s"
                % (u["name"], art.get("target"), u["arch"])
            )
        if u["metadata"].get("jitkc_descriptor") != "vadd.jitkcd.json":
            fail(
                "generic artifact fields %s: jitkc_descriptor %s"
                % (u["name"], u["metadata"])
            )
    jit = load(os.path.join(out, "vadd.kdp.json"))
    if jit["arch"] != ["gfx1151"] or any(
        "jitkc_target" in u["metadata"] for u in jit["kernelDescriptors"]
    ):
        fail("generic artifact fields: JIT KDP arch %s" % jit["arch"])
    jit = load(os.path.join(out, "vadd.gfx11-generic.jit.kdp.json"))
    if jit["arch"] != GFX11_GENERIC or any(
        u["metadata"].get("jitkc_target") != "gfx11-generic"
        for u in jit["kernelDescriptors"]
    ):
        fail("generic artifact fields: generic JIT KDP %s" % json.dumps(jit)[:600])
    fields = [f["name"] for f in load(os.path.join(out, "vadd.kmd.json"))["fields"]]
    if fields[-3:] != ["jitkc_artifact", "jitkc_descriptor", "jitkc_target"]:
        fail("generic artifact fields: KMD fields %s" % fields)
    # --verify-only refuses a generic JIT UKD without its jitkc_target.
    tampered = os.path.join(root, "tampered")
    shutil.copytree(out, tampered)
    kp = os.path.join(tampered, "vadd.gfx11-generic.jit.kdp.json")
    kdp = load(kp)
    del kdp["kernelDescriptors"][0]["metadata"]["jitkc_target"]
    with open(kp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(kdp, f, indent=2)
    rc, j = jitkc_json(jitkc, "hipdnn", desc, "-o", tampered, *layout, "--verify-only")
    if rc == 0 or "jitkc_target" not in json.dumps(j):
        fail(
            "generic artifact fields: --verify-only passed a generic JIT UKD without jitkc_target: %s"
            % json.dumps(j)[:600]
        )
    rc, j = jitkc_json(jitkc, "hipdnn", desc, "-o", out, *layout, "--verify-only")
    if rc != 0 or j.get("verified") is not True:
        fail("generic artifact fields: --verify-only %s" % json.dumps(j)[:600])
    print(
        "generic artifact fields: 3 gfx11-generic objects, artifacts name the target, verified"
    )


def check_rejections(jitkc, K, W):
    """The hipdnn rule errors: each rejected before anything is compiled or written."""
    R = os.path.join(W, "reject")
    shutil.rmtree(R, ignore_errors=True)
    os.makedirs(R)
    rownorm = os.path.join(K, "rownorm", "rownorm.jitkcd.json")

    def variant(kernel, case, edit, extra=None):
        d = os.path.join(R, "src_" + case)
        shutil.copytree(os.path.join(K, kernel), d)
        p = os.path.join(d, kernel + ".jitkcd.json")
        desc = load(p)
        edit(desc)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(desc, f, indent=2)
        for name, content in (extra or {}).items():
            with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as f:
                json.dump(content, f, indent=2)
        return p

    def add_jitkc_knob(desc):
        desc["knobs"].append(
            {"name": "jitkc_x", "type": "int", "values": [1], "default": 1}
        )

    vadd_catalog = {
        "vadd.catalog.json": {
            "archs": {
                "gfx1151": [
                    {
                        "name": "vadd.default",
                        "knobs": {"dtype": "f32", "block": 256},
                    },
                    {"name": "vadd.tuned", "knobs": {"dtype": "f32", "block": 128}},
                ]
            }
        }
    }
    catalog_desc = variant(
        "vadd",
        "catalog",
        lambda desc: desc.update(catalog="vadd.catalog.json"),
        vadd_catalog,
    )

    def catalog_without_block(desc):
        desc.update(catalog="vadd.catalog.json")
        desc["hipdnn"].update(metadata_knobs=["dtype"])

    # vadd.default and vadd.tuned differ only in block, which the KMD then leaves out.
    duplicate_desc = variant(
        "vadd", "duplicate_tuple", catalog_without_block, vadd_catalog
    )
    cases = [
        (
            "metadata_knobs with artifact fields",
            variant(
                "rownorm",
                "metadata_knobs",
                lambda desc: desc["hipdnn"].update(metadata_knobs=["dtype", "block"]),
            ),
            ["--aot", "--arch", "gfx1151"],
            "metadata_knobs",
        ),
        (
            "jitkc_* knob",
            variant("vadd", "jitkc_knob", add_jitkc_knob),
            ["--aot", "--arch", "gfx1151"],
            "reserved",
        ),
        (
            "defaults on a catalog descriptor",
            catalog_desc,
            [
                "--aot",
                "--arch",
                "gfx1151",
                "--aot-select",
                "defaults",
                "--no-artifact-fields",
            ],
            "AOT selection must equal its catalog",
        ),
        (
            "variants with one metadata tuple (AOT)",
            duplicate_desc,
            ["--aot", "--arch", "gfx1151", "--no-artifact-fields"],
            "duplicates the metadata tuple",
        ),
        (
            "variants with one metadata tuple (JIT)",
            duplicate_desc,
            ["--arch", "gfx1151"],
            "duplicates the metadata tuple",
        ),
        (
            "manifest inside -o",
            rownorm,
            ["--aot", "--arch", "gfx1151", "--manifest", "@OUT@/m.json"],
            "inside -o",
        ),
        (
            "bad --aot-select",
            rownorm,
            ["--aot", "--arch", "gfx1151", "--aot-select", "some"],
            "must be",
        ),
        (
            "AOT flags without --aot",
            rownorm,
            ["--arch", "gfx1151", "--no-artifact-fields"],
            "need --aot",
        ),
    ]
    for i, (case, desc, args, needle) in enumerate(cases):
        out = os.path.join(R, "out%d" % i)
        args = [a.replace("@OUT@", out) for a in args]
        rc, j = jitkc_json(jitkc, "hipdnn", desc, "-o", out, *args)
        if rc == 0 or j.get("ok") is not False or needle not in j.get("diagnostic", ""):
            fail(
                "reject %s: expected a diagnostic naming '%s', got rc %d %s"
                % (case, needle, rc, json.dumps(j)[:600])
            )
        if os.path.isdir(out) and any(
            n.endswith((".co", ".kdp.json")) for n in os.listdir(out)
        ):
            fail("reject %s: wrote output before rejecting" % case)
        print("reject %s: %s" % (case, j["diagnostic"][:120]))


def sums(d):
    out = []
    for r, _, names in os.walk(d):
        for n in names:
            if n.endswith(".manifest.json"):
                continue
            p = os.path.join(r, n)
            out.append(
                (
                    os.path.relpath(p, d).replace(os.sep, "/"),
                    hashlib.sha256(open(p, "rb").read()).hexdigest(),
                )
            )
    return sorted(out)


# The COMMENT of each catalog's rule, after "jitkc AOT: " (vaddcat's kernel is vadd too: its arch list tells
# them apart).
ROWNORM, VADD, VADDCAT = (
    "rownorm for gfx1151,gfx942",
    "vadd for gfx1151,gfx11-generic",
    "vadd for gfx1151",
)


def reran(out):
    """The catalogs a build ran, by their rule's COMMENT."""
    return {
        l.split("jitkc AOT: ", 1)[1].strip()
        for l in out.splitlines()
        if "jitkc AOT: " in l
    }


def setup_vaddcat(K):
    """A vadd copy with a catalog file and an imported module from the descriptor's module_paths, so its
    rule depends on both through jitkc's depfile alone."""
    d = os.path.join(K, "vaddcat")
    shutil.copytree(os.path.join(K, "vadd"), d)
    p = os.path.join(d, "vadd.jitkcd.json")
    desc = load(p)
    desc["hipdnn"]["engine"] = "test:vaddcat"
    desc["catalog"] = "vadd.catalog.json"
    desc["module_paths"] = ["modules"]
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(desc, f, indent=2)
    rows = [
        {"name": "vadd.f32", "priority": 1, "knobs": {"dtype": "f32", "block": 256}},
        {"name": "vadd.f16", "priority": 2, "knobs": {"dtype": "f16", "block": 256}},
    ]
    with open(
        os.path.join(d, "vadd.catalog.json"), "w", encoding="utf-8", newline="\n"
    ) as f:
        json.dump({"archs": {"gfx1151": rows}}, f, indent=2)
    os.makedirs(os.path.join(d, "modules", "aotmod"))
    with open(os.path.join(d, "modules", "aotmod", "extra.lua"), "w", newline="") as f:
        f.write("local M = {}\nfunction M.id(v) return v end\nreturn M\n")
    kp = os.path.join(d, "vadd.jitkc")
    text = open(kp, newline="").read()
    if "\ncode:\n" not in text:
        fail("vadd.jitkc has no code: section to import a module from")
    with open(kp, "w", newline="") as f:
        f.write(
            text.replace(
                "\ncode:\n",
                '\ncode:\n  local extra = jitkc.import("aotmod.extra")\n',
                1,
            )
        )


def objects_of(build, m):
    """(the .co files in the catalog's directory, its manifest's objects)."""
    d = os.path.join(build, "aot", m)
    cos = {n for n in os.listdir(d) if n.endswith(".co")}
    return cos, set(
        load(os.path.join(build, "stamps", m + ".manifest.json"))["objects"]
    )


def check_depfile_coverage(ninja, build, K):
    """Editing vaddcat's descriptor, catalog or imported module reruns its rule and no other. The catalog and the
    module reach the rule only through jitkc's depfile. The key covers a module's token stream: a comment edit
    keeps the objects, a code edit changes every key and the old objects go.
    """
    d = os.path.join(K, "vaddcat")

    def edit_json(path, change):
        doc = load(path)
        change(doc)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=2)

    def append_comment(path):
        with open(path, "a", newline="") as f:
            f.write("-- edited\n")

    def edit_code(path):
        text = open(path, newline="").read()
        with open(path, "w", newline="") as f:
            f.write(text.replace("return M\n", "M.edited = true\nreturn M\n", 1))

    edits = [
        (
            "descriptor",
            "vadd.jitkcd.json",
            lambda p: edit_json(p, lambda j: j["hipdnn"].update(doc="edited")),
        ),
        (
            "catalog",
            "vadd.catalog.json",
            lambda p: edit_json(p, lambda j: j["archs"]["gfx1151"].reverse()),
        ),
        (
            "module comment",
            os.path.join("modules", "aotmod", "extra.lua"),
            append_comment,
        ),
        ("module code", os.path.join("modules", "aotmod", "extra.lua"), edit_code),
    ]
    for what, rel, edit in edits:
        before, _ = objects_of(build, "vaddcat")
        path = os.path.join(d, rel)
        edit(path)
        edit_after_build(path, build)
        out = run(ninja + [build])
        if reran(out) != {VADDCAT}:
            fail(
                "edit vaddcat %s: reran %s, expected only vaddcat"
                % (what, sorted(reran(out)))
            )
        after, listed = objects_of(build, "vaddcat")
        if after != listed or len(after) != 2:
            fail(
                "vaddcat after the %s edit: objects %s, manifest %s"
                % (what, sorted(after), sorted(listed))
            )
        if what == "module comment" and before != after:
            fail(
                "vaddcat: a module comment edit changed the objects: %s, before %s"
                % (sorted(after), sorted(before))
            )
        if what == "module code" and before & after:
            fail(
                "vaddcat: objects of the old module code remain: %s"
                % sorted(before & after)
            )
        print("edit vaddcat %s: only vaddcat reran" % what)


def check_stale_objects(ninja, build, K):
    """A knob domain change (vadd's block 256 dropped, default 128) reruns vadd and removes every object the new
    selection does not name; restoring the descriptor gives back the original objects.
    """
    p = os.path.join(K, "vadd", "vadd.jitkcd.json")
    original = open(p, "rb").read()
    before, _ = objects_of(build, "vadd")
    desc = json.loads(original)
    block = next(k for k in desc["knobs"] if k["name"] == "block")
    block["values"] = [v for v in block["values"] if v != 256]
    block["default"] = 128
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(desc, f, indent=2)
    edit_after_build(p, build)
    out = run(ninja + [build])
    if VADD not in reran(out):
        fail("vadd did not rerun after its knob domain changed")
    after, listed = objects_of(build, "vadd")
    if after != listed or len(after) != 6 or before & after:
        fail(
            "vadd after the domain change: objects %s, manifest %s, before %s"
            % (sorted(after), sorted(listed), sorted(before))
        )
    vd = os.path.join(build, "aot", "vadd")
    for arch in ("gfx1151", "gfx11-generic"):
        kdp = load(os.path.join(vd, "vadd.%s.kdp.json" % arch))
        blocks = {u["metadata"]["block"] for u in kdp["kernelDescriptors"]}
        if blocks != {128}:
            fail(
                "vadd %s after the domain change: AOT blocks %s"
                % (arch, sorted(blocks))
            )
    print(
        "vadd domain change: %d stale objects removed, %d new"
        % (len(before), len(after))
    )
    with open(p, "wb") as f:
        f.write(original)
    edit_after_build(p, build)
    run(ninja + [build])
    restored, _ = objects_of(build, "vadd")
    if restored != before:
        fail(
            "vadd after restoring the descriptor: %s, expected %s"
            % (sorted(restored), sorted(before))
        )
    print("vadd restored: the original objects again")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jitkc")
    ap.add_argument("scratch", nargs="?")
    ap.add_argument("--ninja", default=shutil.which("ninja"))
    a = ap.parse_args()
    if not a.ninja:
        fail("ninja not found (pass --ninja)")
    jitkc = os.path.realpath(a.jitkc)
    W = (
        os.path.abspath(a.scratch)
        if a.scratch
        else tempfile.mkdtemp(prefix="jitkc-cmake-aot-")
    )
    os.makedirs(W, exist_ok=True)
    for d in (
        "kernel_copies",
        "build",
        "build2",
        "verify",
        "reject",
        "jit_options",
        "generic",
    ):
        shutil.rmtree(os.path.join(W, d), ignore_errors=True)
    K = os.path.join(W, "kernel_copies")
    for k in ("rownorm", "vadd"):
        shutil.copytree(os.path.join(B, "tests", "kernels", k), os.path.join(K, k))
    # vadd has no hipDNN section; give the scratch copy one (test-only symbols).
    va = os.path.join(K, "vadd", "vadd.jitkcd.json")
    d = json.load(open(va))
    d["hipdnn"] = {
        "symbols": {
            s: "test.vadd." + s
            for s in ("graph_match", "kernel_match", "score", "dispatch")
        }
    }
    json.dump(d, open(va, "w", newline="\n"), indent=2)
    setup_vaddcat(K)
    set_mtime_tree(K, OLD)

    wrapper = os.path.join(W, "jitkc-wrapper.py")
    open(wrapper, "w", newline="\n").write(WRAPPER.format(w=W, jitkc=jitkc))
    os.chmod(wrapper, 0o755)
    os.utime(wrapper, (OLD, OLD))  # a rule input too (the JITKC path)
    wrapper_cmd = wrapper
    if (
        os.name == "nt"
    ):  # a build rule runs a program: give Windows one that runs the wrapper under this Python
        wrapper_cmd = os.path.join(W, "jitkc-wrapper.cmd")
        open(wrapper_cmd, "w", newline="\n").write(
            '@"%s" "%s" %%*\r\n' % (sys.executable, wrapper)
        )
        os.utime(wrapper_cmd, (OLD, OLD))

    ninja = [a.ninja, "-C"]
    cmake_gen = ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=" + a.ninja]
    build, build2 = os.path.join(W, "build"), os.path.join(W, "build2")
    run(
        [
            "cmake",
            "-S",
            HERE,
            "-B",
            build,
            *cmake_gen,
            "-DJITKC=" + wrapper_cmd,
            "-DKERNELS_DIR=" + K,
        ]
    )
    print("== first build")
    out = run(ninja + [build])
    print("\n".join(l for l in out.splitlines() if "jitkc AOT" in l))
    if "jitkc JIT: vadd for gfx1151,gfx942" not in out:
        fail("the JIT-only catalog (AOT_SELECT none) did not run:\n" + out)
    print("== second build (expect no work)")
    out = run(ninja + [build])
    print(out.strip())
    if "no work to do" not in out:
        fail("second build did work")

    print(
        "== edit rownorm.jitkc (expect only rownorm); it is edited again while jitkc runs"
    )
    rms_desc = os.path.join(K, "rownorm", "rownorm.jitkcd.json")
    rms_k = os.path.join(K, "rownorm", "rownorm.jitkc")
    edit_after_build(rms_k, build)
    trigger = os.path.join(W, "edit-during-run")
    open(trigger, "w", newline="\n").write(rms_desc + "\n" + rms_k + "\n")
    out = run(ninja + [build])
    print("\n".join(l for l in out.splitlines() if "jitkc AOT" in l))
    if "AOT: rownorm" not in out:
        fail("rownorm did not rerun")
    if "AOT: vadd" in out:
        fail("vadd reran")
    if os.path.exists(trigger):
        fail("the wrapper did not edit rownorm.jitkc")

    print("== next build (expect only rownorm: the edit saved while jitkc ran)")
    out = run(ninja + [build])
    print("\n".join(l for l in out.splitlines() if "jitkc AOT" in l))
    if "AOT: rownorm" not in out:
        fail("the edit saved while jitkc ran was lost (stale catalog)")
    if "AOT: vadd" in out:
        fail("vadd reran")
    # Every output of the rule (the manifest and the generic descriptors, its byproducts) carries the time the
    # inputs were read, unchanged bytes or not: Ninja then logs that time for its restat rule, whatever the
    # version (cmake/Jitkc.cmake, _jitkc_aot_byproducts).
    stamp = os.stat(os.path.join(build, "stamps", "rownorm.manifest.json")).st_mtime_ns
    for kind in ("kmd", "ued", "umd", "uhd", "udd"):
        f = os.path.join(build, "aot", "rownorm", "rownorm.%s.json" % kind)
        if os.stat(f).st_mtime_ns != stamp:
            fail("%s: mtime differs from the manifest's" % f)

    print("== depfile coverage: vaddcat's descriptor, catalog and module")
    check_depfile_coverage(ninja, build, K)

    print("== knob domain change: stale objects removed")
    check_stale_objects(ninja, build, K)

    print("== deleted output tree (byproducts): only vaddcat reruns")
    shutil.rmtree(os.path.join(build, "aot", "vaddcat"))
    out = run(ninja + [build])
    if reran(out) != {VADDCAT}:
        fail(
            "deleting vaddcat's output reran %s, expected only vaddcat"
            % sorted(reran(out))
        )
    cos, listed = objects_of(build, "vaddcat")
    if not cos or cos != listed:
        fail(
            "vaddcat after rebuilding its deleted output: %s, manifest %s"
            % (sorted(cos), sorted(listed))
        )

    print("== no-op build after the edits")
    out = run(ninja + [build])
    if "no work to do" not in out:
        fail("the build after the edits did work:\n" + out)

    print("== clean rebuild elsewhere: identical names and bytes")
    run(
        [
            "cmake",
            "-S",
            HERE,
            "-B",
            build2,
            *cmake_gen,
            "-DJITKC=" + jitkc,
            "-DKERNELS_DIR=" + K,
        ]
    )
    run(ninja + [build2])
    s1, s2 = sums(os.path.join(build, "aot")), sums(os.path.join(build2, "aot"))
    if s1 != s2:
        fail("outputs differ")
    for m in ("rownorm", "vadd", "vaddcat"):
        o1 = load(os.path.join(build, "stamps", m + ".manifest.json")).get("objects")
        o2 = load(os.path.join(build2, "stamps", m + ".manifest.json")).get("objects")
        if not o1 or o1 != o2:
            fail("%s: manifest objects differ between clean builds (or are empty)" % m)
    print(
        "files: %d identical; .co: %d"
        % (len(s1), sum(n.endswith(".co") for n, _ in s1))
    )

    print("== emitted descriptors")
    check_rownorm(build, K, W)
    check_vadd(build, W)
    check_vadd_jit(build, W)
    check_jit_only_options(W, K, cmake_gen)

    print("== jitkc_aot_verify_* ctests")
    ctest = shutil.which("ctest")
    if not ctest:
        fail("ctest not found on PATH")
    out = run([ctest, "--test-dir", build, "-L", "jitkc", "--output-on-failure"])
    for t in (
        "jitkc_aot_verify_aot_rownorm",
        "jitkc_aot_verify_aot_vadd",
        "jitkc_aot_verify_aot_vaddcat",
    ):
        if not re.search(r"\b%s\b" % re.escape(t), out):
            fail("ctest did not run " + t)
    print("\n".join(l for l in out.splitlines() if "jitkc_aot_verify_" in l))

    print("== --verify-only")
    check_verify(jitkc, build, K, W)

    print("== JIT kernel_source")
    check_jit_kernel_source(jitkc, K, W)

    print("== hipdnn.catalog filter")
    check_catalog_filter(jitkc, K, W)

    print("== generic target with artifact fields")
    check_generic_artifact_fields(jitkc, K, W)

    print("== CLI rejections")
    check_rejections(jitkc, K, W)
    print("PASS")


if __name__ == "__main__":
    main()
