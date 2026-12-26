# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/testruns/envs.py and preflight.py: components and their capabilities, coherence, the Python layer's pin,
the pin ledger; the ownership walk at both levels, with and without `allow_writable_parents`, the job-start re-check
and the built-in preflight, run alone as a file.
"""

import json
import os
import pathlib
import shutil
import stat as statmod
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib.testruns import envs, formats, preflight  # noqa: E402

UID = os.getuid()


def fake_stat(root, overrides=None):
    """os.lstat inside ROOT (with OVERRIDES: path -> (uid, mode)), and a root-owned 0755 folder above it, so a test
    never depends on the folders of the machine it runs on."""
    root = os.path.realpath(root)
    overrides = {os.path.realpath(k): v for k, v in (overrides or {}).items()}

    def stat(p):
        if p in overrides:
            uid, mode = overrides[p]
            return types.SimpleNamespace(st_uid=uid, st_mode=mode)
        if p == root or p.startswith(root + os.sep):
            return os.lstat(p)
        return types.SimpleNamespace(st_uid=0, st_mode=statmod.S_IFDIR | 0o755)

    return stat


class Walk(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        os.chmod(self.tmp, 0o755)
        self.kit = self.make(
            "kit", {"lib/libx.so": "x", "share/doc.txt": "d", "VERSION": "7.1\n"}
        )

    def make(self, name, files, under=None):
        top = os.path.join(under or self.tmp, name)
        os.makedirs(top, mode=0o755)
        os.chmod(top, 0o755)
        for rel, text in files.items():
            p = os.path.join(top, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            os.chmod(os.path.dirname(p), 0o755)
            with open(p, "w") as f:
                f.write(text)
            os.chmod(p, 0o644)
        return top


class TestWalk(Walk):
    def test_a_tree_owned_by_the_account(self):
        stat = fake_stat(self.tmp)
        self.assertEqual(preflight.walk("kit", self.kit, "account", UID, stat=stat), "")
        self.assertEqual(
            preflight.walk("kit", self.kit, "administrator", UID, stat=stat),
            f"kit: {self.kit}/ is owned by uid {UID}, not root",
        )
        with self.assertRaises(ValueError):
            preflight.walk("kit", self.kit, "anyone", UID, stat=stat)

    def test_a_file_owned_by_another_account(self):
        stat = fake_stat(
            self.tmp, {f"{self.kit}/lib/libx.so": (1234, statmod.S_IFREG | 0o644)}
        )
        self.assertEqual(
            preflight.walk("kit", self.kit, "account", UID, stat=stat),
            "kit: lib/libx.so is owned by uid 1234, not root or the job's account",
        )

    def test_writable_folders_in_the_tree_and_on_its_path(self):
        os.chmod(f"{self.kit}/lib", 0o775)
        self.assertEqual(
            preflight.walk("kit", self.kit, "account", UID, stat=fake_stat(self.tmp)),
            "kit: lib/ is writable by group",
        )
        os.chmod(f"{self.kit}/lib", 0o755)
        stat = fake_stat(
            self.tmp, {os.path.dirname(self.tmp): (0, statmod.S_IFDIR | 0o1777)}
        )
        self.assertEqual(
            preflight.walk("kit", self.kit, "account", UID, stat=stat),
            f"kit: {os.path.dirname(self.tmp)}/ on its path is writable by others",
        )

    def test_the_preflight_walks_the_top_and_library_folders_admission_the_whole_tree(
        self,
    ):
        os.chmod(f"{self.kit}/share/doc.txt", 0o666)
        stat = fake_stat(self.tmp)
        self.assertEqual(
            preflight.walk("kit", self.kit, "account", UID, whole=False, stat=stat), ""
        )
        self.assertEqual(
            preflight.walk("kit", self.kit, "account", UID, stat=stat),
            "kit: share/doc.txt is writable by others",
        )

    def place(self, mode=0o777, file_mode=0o644):
        """A folder outside the tree, of MODE, holding libx.so of FILE_MODE."""
        place = self.make("place", {"libx.so": "x"})
        os.chmod(f"{place}/libx.so", file_mode)
        os.chmod(place, mode)
        return place

    def walks(self, whole=True, stop_at=None):
        return preflight.walk(
            "kit",
            self.kit,
            "account",
            UID,
            whole=whole,
            stop_at=stop_at,
            stat=fake_stat(self.tmp),
        )

    def test_a_link_to_a_file_in_a_writable_folder_is_refused(self):
        place = self.place()
        os.symlink(f"{place}/libx.so", f"{self.kit}/lib/liby.so")
        for whole in (True, False):
            with self.subTest(whole=whole):
                self.assertEqual(
                    self.walks(whole),
                    f"kit: {place}/ on its path is writable by others",
                )

    def test_a_link_to_a_writable_file_is_refused(self):
        place = self.place(mode=0o755, file_mode=0o666)
        os.symlink(f"{place}/libx.so", f"{self.kit}/lib/liby.so")
        for whole in (True, False):
            with self.subTest(whole=whole):
                self.assertEqual(
                    self.walks(whole),
                    f"kit: lib/liby.so -> {place}/libx.so is writable by others",
                )

    def test_a_library_folder_linked_to_a_writable_folder_is_refused(self):
        place = self.place()
        shutil.rmtree(f"{self.kit}/lib")
        os.symlink(place, f"{self.kit}/lib")
        for whole in (True, False):
            with self.subTest(whole=whole):
                self.assertEqual(
                    self.walks(whole), f"kit: lib -> {place} is writable by others"
                )

    def test_a_linked_folder_is_walked_where_it_goes(self):
        place = self.place(mode=0o755, file_mode=0o666)
        os.symlink(place, f"{self.kit}/extra")
        self.assertEqual(
            self.walks(), f"kit: extra -> {place}/libx.so is writable by others"
        )
        os.chmod(f"{place}/libx.so", 0o644)
        self.assertEqual(self.walks(), "")

    def test_a_link_out_of_the_storage_folder_is_walked_from_the_root(self):
        """With `allow_writable_parents`, a link inside the storage folder to a place outside it is walked from `/`."""
        os.chmod(self.tmp, 0o777)
        self.addCleanup(os.chmod, self.tmp, 0o755)
        storage = self.make("store", {})
        os.rename(self.kit, f"{storage}/kit")
        self.kit = f"{storage}/kit"
        self.assertEqual(self.walks(stop_at=storage), "")
        place = self.place(mode=0o755)
        os.symlink(f"{place}/libx.so", f"{self.kit}/lib/liby.so")
        self.assertEqual(
            self.walks(stop_at=storage),
            f"kit: {self.tmp}/ on its path is writable by others",
        )

    def test_a_link_to_a_good_place_and_a_dangling_link_pass(self):
        place = self.place(mode=0o755)
        os.symlink(f"{place}/libx.so", f"{self.kit}/lib/liby.so")
        os.symlink(f"{self.tmp}/nothing", f"{self.kit}/lib/libz.so")
        os.symlink("libx.so", f"{self.kit}/lib/libw.so")
        for whole in (True, False):
            with self.subTest(whole=whole):
                self.assertEqual(self.walks(whole), "")

    def test_a_storage_folder_under_a_writable_parent(self):
        os.chmod(self.tmp, 0o775)
        storage = self.make("store", {"envs/e1/bin/python": "p"})
        stat = fake_stat(self.tmp)
        self.assertEqual(
            preflight.walk("envs", storage, "account", UID, stat=stat),
            f"envs: {self.tmp}/ on its path is writable by group",
        )
        self.assertEqual(
            preflight.walk("envs", storage, "account", UID, stop_at=storage, stat=stat),
            "",
        )
        os.chmod(f"{storage}/envs/e1", 0o775)
        self.assertEqual(
            preflight.walk("envs", storage, "account", UID, stop_at=storage, stat=stat),
            "envs: envs/e1/ is writable by group",
        )
        tree = f"{storage}/envs/e1/bin"
        self.assertEqual(
            preflight.walk("e1", tree, "account", UID, stop_at=storage, stat=stat),
            f"e1: {storage}/envs/e1/ is writable by group",
        )
        os.chmod(f"{storage}/envs/e1", 0o755)
        self.assertEqual(
            preflight.walk("e1", tree, "account", UID, stop_at=storage, stat=stat), ""
        )
        stat = fake_stat(self.tmp, {storage: (4321, statmod.S_IFDIR | 0o755)})
        self.assertEqual(
            preflight.walk("e1", tree, "account", UID, stop_at=storage, stat=stat),
            f"e1: {storage}/ is owned by uid 4321, not root or the job's account",
        )

    def test_the_job_start_recheck(self):
        storage = self.make("store", {"trees/kit/lib/a.so": "a"})
        pairs = [(storage, f"{storage}/trees/kit")]
        self.assertEqual(preflight.recheck(pairs, UID, stat=fake_stat(self.tmp)), "")
        stat = fake_stat(
            self.tmp, {f"{storage}/trees": (4321, statmod.S_IFDIR | 0o755)}
        )
        self.assertEqual(
            preflight.recheck(pairs, UID, stat=stat),
            f"{storage}/trees is no longer owned by the job's account",
        )
        os.chmod(storage, 0o777)
        self.assertEqual(
            preflight.recheck(pairs, UID, stat=fake_stat(self.tmp)),
            f"{storage} is no longer owned by the job's account",
        )


class TestPreflight(Walk):
    def doc(self, **fields):
        work, out = os.path.join(self.tmp, "work"), os.path.join(self.tmp, "out")
        for d in (work, out):
            os.makedirs(d, exist_ok=True)
        return formats.stamped(
            "testruns.check_input",
            {"os": "linux", "work": work, "output": out, **fields},
        )

    def test_a_node_that_has_everything(self):
        doc = self.doc(
            programs=["sh"],
            python_modules=["json"],
            folders={"kit": self.kit},
            trees=[
                {
                    "component": "kit",
                    "path": self.kit,
                    "owner": "account",
                    "version_file": "VERSION",
                    "version": "7.1",
                }
            ],
        )
        self.assertEqual(formats.check(doc, "testruns.check_input"), [])
        got = preflight.check(doc, UID, stat=fake_stat(self.tmp))
        self.assertEqual(got["verdict"], "ok")
        self.assertEqual(formats.check(got, "testruns.preflight"), [])

    def test_missing_capabilities_are_named(self):
        doc = self.doc(
            os="plan9",
            programs=["no-such-program-x"],
            python_modules=["no_such_module_x"],
            folders={"data": "/no/such/folder"},
            trees=[
                {
                    "component": "kit",
                    "path": self.kit,
                    "version_file": "VERSION",
                    "version": "7.2",
                }
            ],
        )
        got = preflight.check(doc, UID, stat=fake_stat(self.tmp))
        self.assertEqual(got["verdict"], "cannot_run_here")
        block = got["cannot_run_here"]
        self.assertEqual(block["kind"], "missing_capability")
        self.assertEqual(
            block["missing"],
            [
                "os:plan9",
                "tree:kit",
                "program:no-such-program-x",
                "python_module:no_such_module_x",
                "folder:data",
            ],
        )
        doc = self.doc(
            trees=[{"component": "kit", "path": self.kit, "owner": "administrator"}]
        )
        got = preflight.check(doc, UID, stat=fake_stat(self.tmp))
        self.assertEqual(
            got["cannot_run_here"]["reason"],
            f"kit: {self.kit}/ is owned by uid {UID}, not root",
        )

    def test_a_broken_node(self):
        doc = self.doc()
        open(os.path.join(doc["work"], "left"), "w").close()
        self.assertEqual(preflight.check(doc, UID)["verdict"], "broken")
        os.remove(os.path.join(doc["work"], "left"))
        got = preflight.check(dict(doc, devices=1), UID, devices=lambda: 0)
        self.assertEqual(
            (got["verdict"], got["reason"]), ("broken", "sees 0 accelerators, needs 1")
        )

    def test_it_runs_alone_as_a_file(self):
        alone = os.path.join(self.tmp, "alone")
        os.makedirs(alone)
        shutil.copy(preflight.__file__, alone)
        doc = self.doc(programs=["sh"], recheck=[{"stop": self.tmp, "path": self.kit}])
        src, out = os.path.join(self.tmp, "in.json"), os.path.join(self.tmp, "out.json")
        with open(src, "w") as f:
            json.dump(doc, f)
        for action in ("check", "recheck"):
            done = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    os.path.join(alone, "preflight.py"),
                    action,
                    "--input",
                    src,
                    "--out",
                    out,
                ],
                capture_output=True,
                text=True,
                cwd=alone,
            )
            got = json.loads(pathlib.Path(out).read_text())
            self.assertEqual(
                (done.returncode, got["verdict"]), (0, "ok"), done.stderr + str(got)
            )
            for d in (doc["work"], doc["output"]):
                self.assertEqual(os.listdir(d), [])

    def test_the_job_s_folders_given_on_the_command_line(self):
        doc = self.doc()
        pathlib.Path(doc["work"], "left").write_text(
            "x"
        )  # the input's own work folder is not new
        src, out = os.path.join(self.tmp, "in.json"), os.path.join(self.tmp, "out.json")
        with open(src, "w") as f:
            json.dump(doc, f)
        args = ["check", "--input", src, "--out", out]
        self.assertEqual(preflight.main(args), 1)
        self.assertEqual(json.loads(pathlib.Path(out).read_text())["verdict"], "broken")
        fresh = os.path.join(self.tmp, "fresh")
        os.makedirs(fresh)
        self.assertEqual(preflight.main(args + ["--work", fresh]), 0)
        self.assertEqual(json.loads(pathlib.Path(out).read_text())["verdict"], "ok")

    def test_an_input_edition_the_preflight_can_t_read(self):
        src, out = os.path.join(self.tmp, "in.json"), os.path.join(self.tmp, "out.json")
        with open(src, "w") as f:
            json.dump(dict(self.doc(), edition=2), f)
        preflight.main(["check", "--input", src, "--out", out])
        got = json.loads(pathlib.Path(out).read_text())
        self.assertEqual(
            (got["verdict"], got["reason"]),
            ("broken", "an input edition the reader can't read"),
        )


def base(**fields):
    return {
        "name": "host",
        "kind": "host",
        "provides": {"os": "linux", "programs": ["git"]},
        **fields,
    }


class TestEnvironments(unittest.TestCase):
    def test_capabilities_come_from_the_components(self):
        comps = [
            base(),
            {
                "name": "kit",
                "kind": "tree",
                "source": {"installed": "/opt/kit"},
                "version_file": "V",
                "owner": "administrator",
                "provides": {
                    "programs": ["cc", "git"],
                    "resources": [{"name": "kit-root"}],
                },
            },
            {
                "name": "py",
                "kind": "python",
                "packages": ["pyyaml==6"],
                "provides": {"python_modules": ["yaml"]},
            },
        ]
        self.assertEqual(
            envs.capabilities(comps),
            {
                "os": "linux",
                "programs": ["git", "cc"],
                "python_modules": ["yaml"],
                "resources": {"kit-root": "administrator"},
            },
        )
        self.assertEqual(envs.problems("env", comps), [])

    def test_coherence(self):
        cases = {
            "an environment starts with a base": [{"name": "py", "kind": "python"}],
            "a second base": [base(), base(name="other")],
            "kind 'vm' is not one of": [base(), {"name": "x", "kind": "vm"}],
            "owner administrator only on an installed tree": [
                base(),
                {
                    "name": "t",
                    "kind": "tree",
                    "source": {"archive": "x.tar"},
                    "owner": "administrator",
                },
            ],
            "owner 'root' is not one of": [
                base(),
                {
                    "name": "t",
                    "kind": "tree",
                    "source": {"hook": True},
                    "owner": "root",
                },
            ],
            "an installed tree has a version_file": [
                base(),
                {"name": "t", "kind": "tree", "source": {"installed": "/opt/t"}},
            ],
            "a tree's source is one of": [
                base(),
                {"name": "t", "kind": "tree", "source": {}},
            ],
            "its preparation needs t-root, provided by t, itself or a later component": [
                base(),
                {
                    "name": "t",
                    "kind": "tree",
                    "source": {"archive": "{resource:t-root}/x.tar"},
                    "provides": {"resources": ["t-root"]},
                },
            ],
            "its preparation needs u-root, provided by u, itself or a later component": [
                base(),
                {"name": "t", "kind": "tree", "source": {"git": "{resource:u-root}"}},
                {
                    "name": "u",
                    "kind": "tree",
                    "source": {"hook": True},
                    "provides": {"resources": ["u-root"]},
                },
            ],
            "develop path pkg is not also a tree: source": [
                base(),
                {
                    "name": "py",
                    "kind": "python",
                    "packages": ["tree:req.txt"],
                    "develop": ["pkg"],
                },
            ],
        }
        for words, comps in cases.items():
            with self.subTest(words):
                got = envs.problems("env", comps)
                self.assertTrue(any(words in p for p in got), got)
        self.assertIn(
            "env: host: a host base runs only on the local backend",
            envs.problems("env", [base()], "slurm"),
        )
        prepared = [
            base(),
            {
                "name": "t",
                "kind": "tree",
                "source": {"archive": "x.tar"},
                "owner": "account",
            },
            {
                "name": "py",
                "kind": "python",
                "packages": ["tree:."],
                "develop": ["."],
                "owner": "account",
            },
        ]
        self.assertEqual(envs.problems("env", prepared, "local"), [])
        ordered = [
            base(provides={"os": "linux", "resources": ["r"]}),
            {"name": "t", "kind": "tree", "source": {"git": "{resource:r}"}},
        ]
        self.assertEqual(envs.problems("env", ordered), [])

    def test_the_python_pin_and_its_package_lines(self):
        self.assertEqual(
            envs.python_pin("3.12", "a==1\n"), envs.python_pin("3.12", "a==1\n")
        )
        self.assertNotEqual(
            envs.python_pin("3.12", "a==1\n"), envs.python_pin("3.12", "a==2\n")
        )
        self.assertRegex(envs.python_pin("3.12", ""), r"^3\.12\+[0-9a-f]{16}$")
        with tempfile.TemporaryDirectory() as tree:
            pathlib.Path(tree, "req.txt").write_text(
                "# deps\nnumpy==2.0  # pinned\n\npyyaml\n"
            )
            comp = {"packages": ["pytest==8", "tree:req.txt", "from_plan"]}
            self.assertEqual(
                envs.package_lines(comp, tree), ["pytest==8", "numpy==2.0", "pyyaml"]
            )
            with self.assertRaises(ValueError):
                envs.package_lines({"packages": ["tree:../x"]}, tree)


class TestWhereComponentsSit(unittest.TestCase):
    COMPONENTS = [
        base(),
        {
            "name": "kit",
            "kind": "tree",
            "source": {"installed": "/opt/kit"},
            "owner": "administrator",
            "version_file": "VERSION",
            "provides": {"resources": ["kit"]},
        },
        {
            "name": "py",
            "kind": "python",
            "packages": [],
            "provides": {"resources": ["pyenv"]},
        },
    ]

    def test_paths_of_components_and_resources(self):
        paths = envs.component_paths(
            self.COMPONENTS, {"py": "/store/envs/py-1", "host": "/x"}
        )
        self.assertEqual(paths, {"kit": "/opt/kit", "py": "/store/envs/py-1"})
        self.assertEqual(envs.component_paths(self.COMPONENTS), {"kit": "/opt/kit"})
        self.assertEqual(
            envs.resource_paths(self.COMPONENTS, paths),
            {"kit": "/opt/kit", "pyenv": "/store/envs/py-1"},
        )

    def test_the_preflight_input(self):
        paths = {"kit": "/opt/kit", "py": "/store/envs/py-1"}
        job = {
            "requirements": {
                "os": "linux",
                "programs": ["cmake"],
                "python_modules": ["numpy"],
                "resources": [
                    {"name": "kit", "owner": "administrator"},
                    "pyenv",
                    "absent",
                ],
                "accelerator": {"targets": ["t1"]},
            }
        }
        doc = envs.check_input(
            job, self.COMPONENTS, paths=paths, pins={"kit": "7.1", "py": "p"}
        )
        self.assertEqual(formats.check(doc, "testruns.check_input"), [])
        self.assertEqual(
            (doc["os"], doc["programs"], doc["python_modules"], doc["devices"]),
            ("linux", ["cmake"], ["numpy"], 1),
        )
        self.assertEqual(
            doc["folders"], {"kit": "/opt/kit", "pyenv": "/store/envs/py-1"}
        )
        self.assertEqual(
            doc["trees"],
            [
                {
                    "component": "kit",
                    "path": "/opt/kit",
                    "owner": "administrator",
                    "version_file": "VERSION",
                    "version": "7.1",
                }
            ],
        )
        self.assertNotIn("recheck", doc)
        # A storage folder whose parents may be writable: what sits in it is walked from it, and re-checked.
        walked = envs.check_input(
            job, self.COMPONENTS, paths=paths, pins={}, storage=["/store"]
        )
        self.assertNotIn("recheck", walked)
        rechecked = envs.check_input(
            job, self.COMPONENTS, paths=paths, pins={}, storage=["/store"], recheck=True
        )
        self.assertEqual(
            rechecked["recheck"], [{"stop": "/store", "path": "/store/envs/py-1"}]
        )
        self.assertEqual(formats.check(rechecked, "testruns.check_input"), [])
        kit_in_store = envs.check_input(
            job,
            self.COMPONENTS,
            paths=dict(paths, kit="/store/kit"),
            pins={},
            storage=["/store"],
        )
        self.assertEqual(kit_in_store["trees"][0]["from"], "/store")


class TestLedger(unittest.TestCase):
    def test_a_candidate_through_approval_and_decline(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = envs.Ledger(envs.ledger_folder(d))
            self.assertEqual(ledger.pins("env"), {})
            ledger.set_pin("env", "kit", "7.1")
            self.assertEqual(
                ledger.entry("env", "kit"),
                {"active": None, "candidate": "7.1", "cited": []},
            )
            self.assertEqual(ledger.pins("env"), {})
            self.assertEqual(ledger.approve("env"), {"kit": "7.1"})
            self.assertEqual(ledger.pins("env"), {"kit": "7.1"})
            ledger.cite("env", {"kit": "7.1"})
            ledger.set_pin("env", "kit", "7.2")
            ledger.set_pin("env", "kit", "7.3")
            self.assertEqual(ledger.decline("env"), {"kit": "7.3"})
            self.assertEqual(
                ledger.entry("env", "kit"),
                {"active": "7.1", "candidate": None, "cited": ["7.1"]},
            )
            with self.assertRaises(ValueError):
                ledger.approve("env")
            ledger.release("env", {"kit": "7.1"})
            self.assertEqual(ledger.entry("env", "kit")["cited"], [])
            self.assertEqual(oct(os.stat(ledger.path).st_mode & 0o777), "0o600")
            self.assertEqual(ledger.path, pathlib.Path(d) / "testruns" / "pins.json")


if __name__ == "__main__":
    unittest.main()
