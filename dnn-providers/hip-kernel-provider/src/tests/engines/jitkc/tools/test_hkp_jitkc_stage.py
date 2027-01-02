#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Host tests of hkp_jitkc_stage.py (the engine tree's tools directory), the step that stages a jitKC catalog into
the product arch content root.

The packer is replaced by a stub that copies the private source root into a shard for every arch an AOT KDP's
`arch` lists, as the real packer narrows KDPs, and records its command line. So these cases test the staging logic
only: which shards a JIT KDP reaches and with which `arch` (always the shard's processor, never a generic target's
name), that a generic target's entries keep their jitkc_target, what a shard no AOT KDP reaches gets, and which
bundle files are copied.

  test_hkp_jitkc_stage.py [--script PATH]    PATH: the staging script (default: found from this file)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parents[3] / "engines" / "jitkc" / "tools" / "hkp_jitkc_stage.py"

GENERICS = {
    "generics": {
        "gfx11-generic": [
            "gfx1100",
            "gfx1101",
            "gfx1102",
            "gfx1103",
            "gfx1150",
            "gfx1151",
            "gfx1152",
            "gfx1153",
        ],
        "gfx12-generic": ["gfx1200", "gfx1201"],
    }
}
GFX11 = GENERICS["generics"]["gfx11-generic"]

# The stub packer: every file of the source root goes into each shard an AOT KDP lists (or a generic one with the
# shard as a member, as the real packer's per-chip copies), with that KDP narrowed to the shard. It writes no shard
# no KDP reaches, as the real packer skips such an arch.
STUB = r"""
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1]
Path(opt("--out-root")).parent.joinpath("stub-argv.json").write_text(json.dumps(args))
src = Path(opt("--source-root"))
out = Path(opt("--out-root"))
generics = json.loads(Path(opt("--generic-targets-json")).read_text())["generics"]
for arch in opt("--arches").split(","):
    reached = False
    for kdp in src.rglob("*.kdp.json"):
        doc = json.loads(kdp.read_text())
        if any(e == arch or arch in generics.get(e, ()) for e in doc["arch"]):
            reached = True
    if not reached:
        continue
    for path in src.rglob("*"):
        if path.is_file():
            dest = out / arch / path.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.name.endswith(".kdp.json"):
                doc = json.loads(path.read_text())
                if not any(e == arch or arch in generics.get(e, ()) for e in doc["arch"]):
                    continue
                doc["arch"] = [arch]
                dest.write_text(json.dumps(doc))
            else:
                shutil.copy2(path, dest)
    (out / arch / "kpack").mkdir(parents=True, exist_ok=True)
    (out / arch / "kpack" / "stub.kpack").write_text("")
"""

DESCRIPTORS = ("e.ued.json", "e.udd.json", "e.umd.json", "e.kmd.json", "e.uhd.json")


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, (dict, list)):
        content = json.dumps(content, indent=2)
    path.write_text(content, encoding="utf-8")


def jit_kdp(arch, target=None):
    """A JIT KDP as `jitkc hipdnn` writes one: the processors' (`arch` the processors), or a generic target's
    (`arch` its members, every UKD's jitkc_target the generic target)."""
    meta = {"jitkc_target": target} if target else {}
    return {
        "name": "jitkc:e",
        "arch": arch,
        "kernelDescriptors": [
            {
                "name": "e.v%d" % i,
                "kernel_source": {"kind": "jitkc", "descriptor": "e.jitkcd.json"},
                "metadata": dict(meta, block=64 * (i + 1)),
            }
            for i in range(2)
        ],
    }


def aot_kdp(arch):
    return {
        "name": "jitkc:e",
        "arch": arch,
        "kernelDescriptors": [
            {
                "name": "e.aot",
                "arch": arch,
                "kernel_source": {"kind": "hsaco", "file": "e-0.co", "symbol": "e"},
                "metadata": {"block": 256},
            }
        ],
    }


def catalog(root, jit_arch, aot=None, auxiliary=True, generic_jit=()):
    """A catalog as `jitkc hipdnn` writes one: the descriptors, the processors' JIT KDP (none when `jit_arch` is
    None), a JIT KDP per generic target of `generic_jit`, the AOT KDPs `aot` names ({file: arch list}), the bundle
    and an auxiliary's bundle."""
    for name in DESCRIPTORS:
        write(root / name, {"name": name})
    if jit_arch is not None:
        write(root / "e.kdp.json", jit_kdp(jit_arch))
    for generic in generic_jit:
        write(
            root / ("e.%s.jit.kdp.json" % generic),
            jit_kdp(GENERICS["generics"][generic], generic),
        )
    for file, arch in (aot or {}).items():
        write(root / file, aot_kdp(arch))
        write(root / "e-0.co", "object")
    write(root / "e.manifest.json", {})
    write(root / "e.jitkcd.json", {"kernel": "e.jitkc"})
    write(root / "e.jitkc", "kernel")
    write(root / "jitkc_modules" / "digests.json", {})
    write(root / "jitkc_modules" / "std" / "reduce.lua", "-- module")
    if auxiliary:
        aux = root / "jitkc_aux" / "pre"
        write(aux / "pre.jitkcd.json", {"kernel": "pre.jitkc"})
        write(aux / "pre.jitkc", "kernel")
        write(aux / "jitkc_modules" / "digests.json", {})
        write(aux / "jitkc_modules" / "pre_common" / "tile.lua", "-- module")


class StageTest(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="hkp_jitkc_stage_"))
        self.catalog = self.work / "catalog"
        self.content = self.work / "content"
        self.generics = self.work / "generics.json"
        write(self.generics, GENERICS)
        self.stub = self.work / "stub_pack.py"
        write(self.stub, STUB)

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def stage(self, arches):
        cmd = [
            sys.executable,
            str(SCRIPT),
            "--catalog",
            str(self.catalog),
            "--name",
            "e",
            "--arches",
            ",".join(arches),
            "--work",
            str(self.work / "stage"),
            "--content-root",
            str(self.content),
            "--record",
            str(self.work / "staged.txt"),
            "--stamp",
            str(self.work / "stamp"),
            "--generic-targets-json",
            str(self.generics),
            "--python",
            sys.executable,
            "--pack-tool",
            str(self.stub),
            "--",
        ]
        return subprocess.run(cmd, capture_output=True, text=True)

    def staged(self, arch, rel):
        return self.content / arch / "jitkc" / "e" / rel

    def jit_arch(self, arch):
        path = self.staged(arch, "e.kdp.json")
        self.assertTrue(path.is_file(), "no JIT KDP staged for %s" % arch)
        return json.loads(path.read_text(encoding="utf-8"))["arch"]

    def assert_ok(self, run):
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def generic_jit(self, arch, generic):
        path = self.staged(arch, "e.%s.jit.kdp.json" % generic)
        self.assertTrue(path.is_file(), "no %s JIT KDP staged for %s" % (generic, arch))
        return json.loads(path.read_text(encoding="utf-8"))

    def assert_no_generic_stamp(self):
        """No KDP in the content root, nor any UKD in one, is stamped with a generic target's name."""
        for path in self.content.rglob("*.kdp.json"):
            doc = json.loads(path.read_text(encoding="utf-8"))
            stamps = list(doc["arch"]) + [
                e for u in doc["kernelDescriptors"] for e in u.get("arch", [])
            ]
            self.assertFalse(
                [e for e in stamps if e in GENERICS["generics"]],
                "%s is stamped %s" % (path, stamps),
            )

    def test_a_generic_jit_kdp_reaches_each_member_shard_stamped_for_the_processor(
        self,
    ):
        catalog(
            self.catalog,
            ["gfx942"],
            {"e.gfx942.kdp.json": ["gfx942"], "e.gfx11-generic.kdp.json": GFX11},
            generic_jit=["gfx11-generic"],
        )
        self.assert_ok(self.stage(["gfx942", "gfx1101", "gfx1151"]))
        self.assertEqual(self.jit_arch("gfx942"), ["gfx942"])
        self.assertFalse(self.staged("gfx942", "e.gfx11-generic.jit.kdp.json").exists())
        for arch in ("gfx1101", "gfx1151"):
            # Narrowed to the processor, as the packer narrows the prebuilt KDP; the entries keep their
            # jitkc_target, the generic target the adapter compiles them for.
            doc = self.generic_jit(arch, "gfx11-generic")
            self.assertEqual(doc["arch"], [arch])
            ukds = doc["kernelDescriptors"]
            self.assertEqual(len(ukds), 2)
            for ukd in ukds:
                self.assertEqual(ukd["metadata"]["jitkc_target"], "gfx11-generic")
                self.assertNotIn("arch", ukd)
            self.assertFalse(self.staged(arch, "e.kdp.json").exists())
        self.assert_no_generic_stamp()
        argv = json.loads((self.work / "stage" / "stub-argv.json").read_text())
        self.assertEqual(
            argv[argv.index("--generic-targets-json") + 1], str(self.generics)
        )

    def test_a_jit_kdp_stamped_with_a_generic_target_is_refused(self):
        catalog(
            self.catalog,
            ["gfx942", "gfx11-generic"],
            {"e.gfx942.kdp.json": ["gfx942"], "e.gfx11-generic.kdp.json": GFX11},
        )
        run = self.stage(["gfx942", "gfx1101"])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("gfx11-generic", run.stderr)
        self.assertIn("jitkc_target", run.stderr)
        self.assertFalse((self.work / "stamp").exists())

    def test_a_ukd_stamped_with_a_generic_target_is_refused(self):
        catalog(self.catalog, ["gfx942", "gfx1101"], {"e.gfx942.kdp.json": ["gfx942"]})
        doc = json.loads((self.catalog / "e.kdp.json").read_text())
        doc["kernelDescriptors"][0]["arch"] = ["gfx12-generic"]
        write(self.catalog / "e.kdp.json", doc)
        run = self.stage(["gfx942", "gfx1101"])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("gfx12-generic", run.stderr)

    def test_a_processor_and_its_generic_target_both_stay(self):
        catalog(
            self.catalog,
            ["gfx1101"],
            {"e.gfx11-generic.kdp.json": GFX11},
            generic_jit=["gfx11-generic"],
        )
        self.assert_ok(self.stage(["gfx1101", "gfx1100"]))
        self.assertEqual(self.jit_arch("gfx1101"), ["gfx1101"])
        self.assertNotIn(
            "jitkc_target",
            json.loads(self.staged("gfx1101", "e.kdp.json").read_text())[
                "kernelDescriptors"
            ][0]["metadata"],
        )
        self.assertEqual(
            self.generic_jit("gfx1101", "gfx11-generic")["arch"], ["gfx1101"]
        )
        self.assertEqual(
            self.generic_jit("gfx1100", "gfx11-generic")["arch"], ["gfx1100"]
        )
        self.assertFalse(self.staged("gfx1100", "e.kdp.json").exists())
        self.assert_no_generic_stamp()

    def test_a_ukds_own_arch_is_narrowed_like_its_kdps(self):
        catalog(self.catalog, ["gfx942", "gfx1101"], {"e.gfx942.kdp.json": ["gfx942"]})
        doc = json.loads((self.catalog / "e.kdp.json").read_text())
        doc["kernelDescriptors"][0]["arch"] = ["gfx942", "gfx1101"]
        doc["kernelDescriptors"][1]["arch"] = ["gfx942"]
        write(self.catalog / "e.kdp.json", doc)
        self.assert_ok(self.stage(["gfx942", "gfx1101"]))
        ukds = json.loads(self.staged("gfx1101", "e.kdp.json").read_text())[
            "kernelDescriptors"
        ]
        self.assertEqual(
            [(u["name"], u["arch"]) for u in ukds], [("e.v0", ["gfx1101"])]
        )

    def test_every_shard_gets_each_auxiliarys_own_modules(self):
        catalog(
            self.catalog,
            ["gfx942"],
            {"e.gfx942.kdp.json": ["gfx942"]},
            generic_jit=["gfx12-generic"],
        )
        self.assert_ok(self.stage(["gfx942", "gfx1201"]))
        for arch in ("gfx942", "gfx1201"):
            for rel in (
                "e.jitkcd.json",
                "e.jitkc",
                "jitkc_modules/std/reduce.lua",
                "jitkc_aux/pre/pre.jitkcd.json",
                "jitkc_aux/pre/pre.jitkc",
                "jitkc_aux/pre/jitkc_modules/digests.json",
                "jitkc_aux/pre/jitkc_modules/pre_common/tile.lua",
            ):
                self.assertTrue(
                    self.staged(arch, rel).is_file(), "%s: %s not staged" % (arch, rel)
                )

    def test_an_all_jit_catalog_stages_into_every_shard_it_names(self):
        # AOT_SELECT none: no AOT KDP, so there is nothing to pack, and every shard gets the descriptors as the
        # catalog wrote them.
        catalog(self.catalog, ["gfx942"], generic_jit=["gfx12-generic"])
        self.assert_ok(self.stage(["gfx942", "gfx1200", "gfx1201"]))
        self.assertFalse(
            (self.work / "stage" / "stub-argv.json").exists(), "the packer ran"
        )
        self.assertEqual(self.jit_arch("gfx942"), ["gfx942"])
        for arch in ("gfx942", "gfx1200", "gfx1201"):
            if arch != "gfx942":
                self.assertEqual(
                    self.generic_jit(arch, "gfx12-generic")["arch"], [arch]
                )
            for name in DESCRIPTORS:
                staged = self.staged(arch, name)
                self.assertTrue(staged.is_file(), "%s: %s not staged" % (arch, name))
                self.assertEqual(
                    staged.read_bytes(), (self.catalog / name).read_bytes()
                )
            self.assertTrue(
                self.staged(
                    arch, "jitkc_aux/pre/jitkc_modules/pre_common/tile.lua"
                ).is_file()
            )
            self.assertFalse(self.staged(arch, "e.manifest.json").exists())
        record = (self.work / "staged.txt").read_text().splitlines()
        self.assertIn("gfx1201/jitkc/e/e.ued.json", record)
        self.assert_no_generic_stamp()

    def test_a_shard_nothing_reaches_is_an_error(self):
        catalog(
            self.catalog,
            None,
            {"e.gfx11-generic.kdp.json": GFX11},
            generic_jit=["gfx11-generic"],
        )
        run = self.stage(["gfx1101", "gfx1201"])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("gfx1201", run.stderr)
        self.assertFalse((self.work / "stamp").exists())

    def test_a_jit_kdp_without_an_arch_list_is_refused(self):
        catalog(self.catalog, [])
        run = self.stage(["gfx942"])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("has no `arch` list", run.stderr)


if __name__ == "__main__":
    if "--script" in sys.argv:
        i = sys.argv.index("--script")
        SCRIPT = Path(sys.argv[i + 1]).resolve()
        del sys.argv[i : i + 2]
    unittest.main(verbosity=2)
