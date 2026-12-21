# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Golden routing of the differential harness (run_diff.py).

Each parity family is anchored in the golden file beside its emitters: a
platform family in tests/instances/differential/golden, a library family in
library/tests/parity/golden. These tests pin that routing and the checks that
refuse a family blessed in the wrong file (GOLDEN MISROUTED) or in both
(GOLDEN CONFLICT).

They live here, not beside run_diff.py in differential/, because CMake leaves
that directory out of the installed test tree, so its tests run in no installed
CTest entry. run_diff.py and the golden files it reads are installed beside
this file (tests/instances/differential, tests/library/tests/parity), so these
tests run in the installed rocke_pytest_* part for tests/instances as well as
in run_all.py's pytest pass over the source tree.

Host-only. The gate tests run main()'s golden step over a temp tree with the
reference emitters stubbed; the real-tree tests read the committed goldens and
skip in a platform-only tree. Importing run_diff creates its /tmp working dir.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

# The differential harness is runner tooling, not a package; import it by path,
# the way its other callers do. The same relative location holds in the source
# and the installed tree.
sys.path.insert(0, str(Path(__file__).resolve().parent / "differential"))

import run_diff  # noqa: E402 -- after sys.path shim
from rocke.tests import ci_shard


class TestGoldenRouting(unittest.TestCase):
    """Each family is anchored in the golden file beside its emitters.

    A family checked against the wrong file finds none of its configs blessed
    there, so they read as NEW (informational) and the check would print
    GOLDEN OK. These tests pin the routing and the checks that refuse it.
    """

    def test_the_tree_routes_library_families_to_the_library_golden(self):
        fams = dict(run_diff.find_families(python_only=True))
        if not run_diff.LIB_PARITY.is_dir():
            self.skipTest("platform-only tree: no library parity families")
        # One real family from each home, so a rename shows up here.
        self.assertEqual(fams["batched_gemm"], run_diff.PARITY)
        self.assertEqual(fams["conv_abi"], run_diff.LIB_PARITY)
        for name, src_dir in fams.items():
            with self.subTest(family=name):
                expected = (
                    run_diff.LIB_GOLDEN_FILE
                    if src_dir == run_diff.LIB_PARITY
                    else run_diff.GOLDEN_FILE
                )
                self.assertEqual(run_diff.golden_file_for(src_dir), expected)
        self.assertNotEqual(run_diff.LIB_GOLDEN_FILE, run_diff.GOLDEN_FILE)

    def test_the_committed_goldens_bless_each_family_in_its_home_only(self):
        if not run_diff.LIB_GOLDEN_FILE.exists():
            self.skipTest("platform-only tree: no library golden")
        fams = run_diff.find_families(python_only=True)
        stores = {
            path: run_diff.GoldenStore.load(path)
            for path in (run_diff.GOLDEN_FILE, run_diff.LIB_GOLDEN_FILE)
        }
        for name, src_dir in fams:
            home = run_diff.golden_file_for(src_dir)
            for path, store in stores.items():
                if path == home:
                    continue
                blessed = set(store.section(run_diff.IR_CANONICAL, None))
                for flavor in store.ll:
                    blessed |= set(store.section(run_diff.LL, flavor))
                with self.subTest(family=name, file=str(path)):
                    self.assertNotIn(name, blessed)


class TestFamiliesThatBuildNoKernel(unittest.TestCase):
    """A family that builds no kernel prints the same text at every LLVM flavor,
    so a golden run emits it at its first flavor only and holds that output to
    every flavor's golden (run_diff.NO_KERNEL_FAMILIES, emission_flavors)."""

    FLAVORS = ("llvm20", "llvm22", "llvm23", "llvm24")

    def test_the_committed_golden_of_each_is_the_same_at_every_flavor(self):
        """What makes one emission enough: a difference between flavors would
        show here, in the goldens the full record wrote."""
        fams = dict(run_diff.find_families(python_only=True))
        for name in run_diff.NO_KERNEL_FAMILIES:
            if name not in fams:
                continue  # a platform-only tree has no library families
            store = run_diff.GoldenStore.load(run_diff.golden_file_for(fams[name]))
            sections = {
                flavor: store.section(run_diff.LL, flavor).get(name)
                for flavor in store.ll
            }
            with self.subTest(family=name):
                self.assertTrue(all(sections.values()), sections.keys())
                self.assertEqual(
                    len({json.dumps(s, sort_keys=True) for s in sections.values()}), 1
                )

    def test_one_is_emitted_once_and_fills_every_flavor(self):
        emitted = []

        def reference(name, mode, canonical, src_dir, flavors, configs):
            emitted.append((name, flavors))
            return {flavor: {"0": f"{name}@{flavor}"} for flavor in flavors}, None

        families = [("conv_abi", Path("lib")), ("plat", Path("platform"))]
        with mock.patch.object(run_diff, "python_reference_shas", reference):
            results = run_diff.python_reference_families(
                families, list(self.FLAVORS), "ll", False, 2, config_ends={}
            )
        # One emitter process per family: a kernel family's process emits
        # every flavor, so each config is built once.
        self.assertEqual(
            sorted(emitted), [("conv_abi", ("llvm20",)), ("plat", self.FLAVORS)]
        )
        for flavor in self.FLAVORS:
            shas, errors = results[flavor]
            self.assertEqual(errors, [])
            self.assertEqual(shas["conv_abi"], {"0": "conv_abi@llvm20"})
            self.assertEqual(shas["plat"], {"0": f"plat@{flavor}"})

    def test_a_failed_emission_fails_every_flavor(self):
        def reference(name, mode, canonical, src_dir, flavors, configs):
            return {}, "emitter crashed"

        with mock.patch.object(run_diff, "python_reference_shas", reference):
            results = run_diff.python_reference_families(
                [("conv_abi", Path("lib"))],
                list(self.FLAVORS),
                "ll",
                False,
                1,
                config_ends={},
            )
        for flavor in self.FLAVORS:
            self.assertEqual(results[flavor], ({}, [("conv_abi", "emitter crashed")]))


class TestConfigChunks(unittest.TestCase):
    """A golden run splits each family's configs over emitter processes of
    about run_diff.CONFIGS_PER_PROCESS of its blessed configs each
    (config_chunks), process k of n running every n-th config from k."""

    SIZE = run_diff.CONFIGS_PER_PROCESS
    LIMIT = run_diff.config_limit("gemm")

    def test_a_family_is_split_by_its_blessed_configs(self):
        self.assertEqual(
            run_diff.config_chunks("gemm", 2 * self.SIZE + 6),
            [range(0, self.LIMIT, 3), range(1, self.LIMIT, 3), range(2, self.LIMIT, 3)],
        )
        self.assertEqual(
            run_diff.config_chunks("gemm", 2 * self.SIZE),
            [range(0, self.LIMIT, 2), range(1, self.LIMIT, 2)],
        )

    def test_a_family_without_blessed_configs_is_one_process(self):
        self.assertEqual(run_diff.config_chunks("gemm", 0), [range(0, self.LIMIT)])

    def test_the_chunks_cover_every_config_up_to_the_limit_once(self):
        size = self.SIZE
        for blessed_end in (
            1,
            size - 1,
            size,
            size + 1,
            4 * size,
            self.LIMIT,
            self.LIMIT + 100,
        ):
            chunks = run_diff.config_chunks("gemm", blessed_end)
            with self.subTest(blessed_end=blessed_end):
                self.assertEqual(
                    sorted(index for chunk in chunks for index in chunk),
                    list(range(self.LIMIT)),
                )


# An emitter of 75 configs, each printing "config <index>"; each run appends the
# config it ran to calls-<pid>.txt beside it, so a test sees which process ran
# which config (``_configs_by_process``). Each process has a file of its own:
# appends of two processes to one file can lose lines on Windows. Config 50
# ends its process when the file crash.txt is beside it.
_CHUNKED_EMITTER = """
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    index = int(sys.argv[1])
    if index >= 75:
        sys.stderr.write(f"unknown config {index}\\n")
        return 1
    with open(HERE / f"calls-{os.getpid()}.txt", "a", encoding="ascii") as calls:
        calls.write(f"{index}\\n")
    if index == 50 and (HERE / "crash.txt").exists():
        os._exit(124)
    sys.stdout.write(f"config {index}")
    return 0
"""


def _configs_by_process(parity: Path) -> list[list[int]]:
    """The configs each emitter process ran, in run order, one list per
    process (``_CHUNKED_EMITTER``'s calls-<pid>.txt files), sorted."""
    return sorted(
        [int(line) for line in calls.read_text().splitlines()]
        for calls in parity.glob("calls-*.txt")
    )


class TestChunkedGoldenRun(unittest.TestCase):
    """python_reference_families runs a family's config_chunks ranges in their
    own processes and merges them back into one set of hashes per family."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parity = Path(tmp.name) / "parity"
        self.parity.mkdir()
        (self.parity / "fam_emit.py").write_text(_CHUNKED_EMITTER)
        golden = Path(tmp.name) / "golden" / "llvm_gfx_all.json"
        store = run_diff.GoldenStore()
        # Blessed up to config 69, so two processes; the emitter holds five
        # configs more.
        store.record(run_diff.LL, "llvm20", {"fam": {"69": "blessed"}})
        store.save(golden)
        patcher = mock.patch.object(run_diff, "GOLDEN_FILE", golden)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_family(self):
        return run_diff.python_reference_families(
            [("fam", self.parity)], ["llvm20"], "ll", False, 4
        )["llvm20"]

    def test_the_chunks_merge_into_every_config_of_the_family(self):
        shas, errors = self.run_family()
        self.assertEqual(errors, [])
        self.assertEqual(
            shas["fam"],
            {
                str(index): hashlib.sha256(f"config {index}".encode()).hexdigest()
                for index in range(75)
            },
        )
        self.assertEqual(
            _configs_by_process(self.parity),
            [list(range(0, 75, 2)), list(range(1, 75, 2))],
        )

    def test_an_emitter_without_ll_at_flavors_runs_once_per_flavor(self):
        """The emitter ignores its mode, so it never acknowledges
        LL_AT_FLAVORS_MODE: the worker runs it in ll mode at each flavor."""
        flavors = ["llvm20", "llvm22"]
        results = run_diff.python_reference_families(
            [("fam", self.parity)], flavors, "ll", False, 4
        )
        expected = {
            str(index): hashlib.sha256(f"config {index}".encode()).hexdigest()
            for index in range(75)
        }
        for flavor in flavors:
            shas, errors = results[flavor]
            self.assertEqual(errors, [])
            self.assertEqual(shas["fam"], expected)
        runs = collections.Counter(
            index for ran in _configs_by_process(self.parity) for index in ran
        )
        # The first config of each process also ran once in the mode it ignored.
        self.assertEqual(runs, {i: 3 if i in (0, 1) else 2 for i in range(75)})

    def test_a_crash_in_one_chunk_fails_the_family(self):
        (self.parity / "crash.txt").write_text("")
        _shas, errors = self.run_family()
        # One error, from the process that runs the even configs.
        [(family, error)] = errors
        self.assertEqual(family, "fam")
        self.assertTrue(error.startswith("Python batch failed: "), error)
        self.assertEqual(error.splitlines()[-1], "active config 50")
        self.assertNotIn("active config 49\n", error)


class GoldenGateTree(unittest.TestCase):
    """main()'s golden step over a temp tree: a platform family ``plat`` and a
    library family ``libfam``, each with its own golden file. Holds no tests."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.parity = root / "platform" / "parity"
        self.lib_parity = root / "library" / "parity"
        for d, name in ((self.parity, "plat"), (self.lib_parity, "libfam")):
            d.mkdir(parents=True)
            (d / f"{name}_emit.py").write_text("")
        self.golden = root / "platform" / "golden" / "llvm_gfx_all.json"
        self.lib_golden = self.lib_parity / "golden" / "llvm_gfx_all.json"
        for name, value in (
            ("PARITY", self.parity),
            ("LIB_PARITY", self.lib_parity),
            ("GOLDEN_FILE", self.golden),
            ("LIB_GOLDEN_FILE", self.lib_golden),
        ):
            patcher = mock.patch.object(run_diff, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, {"ROCKE_LLVM_FLAVOR": "llvm23"})
        env.start()
        self.addCleanup(env.stop)
        self.current = {"plat": {"0": "p0"}, "libfam": {"0": "l0"}}

    def bless(self, path, shas):
        store = run_diff.GoldenStore()
        store.record(run_diff.LL, "llvm23", shas)
        store.save(path)

    def main(self, step, *extra):
        argv = ["run_diff.py", "--python-only", step, "--flavor", "llvm23", *extra]
        out = io.StringIO()
        reference = mock.patch.object(
            run_diff, "python_reference_families", side_effect=self.reference_families
        )
        argv_patch = mock.patch.object(sys, "argv", argv)
        with reference, argv_patch, contextlib.redirect_stdout(out):
            code = run_diff.main()
        return code, out.getvalue()

    def reference_families(self, fams, flavors, *args):
        """The stand-in for the Python emitters: ``self.current``'s hashes. It
        keeps the run's config selection (its last argument) in
        ``self.selection``."""
        self.selection = args[-1]
        shas = {name: self.current[name] for name, _ in fams}
        return {flavor: (shas, []) for flavor in flavors}


class TestBlessedDuplicates(GoldenGateTree):
    """--blessed-duplicates: a blessed config whose LLVM IR at every flavor is
    that of a lower config of its family is checked (check), left out (skip),
    or checked alone (only); skip and only together check every config."""

    def setUp(self):
        super().setUp()
        self.bless(self.golden, {"plat": {"0": "a", "1": "a", "2": "b", "3": "b"}})
        self.bless(self.lib_golden, {"libfam": {"0": "l0"}})

    def test_skip_leaves_the_duplicates_out(self):
        self.current = {"plat": {"0": "a", "2": "b"}, "libfam": {"0": "l0"}}
        code, out = self.main("--check-golden", "--blessed-duplicates", "skip")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.selection.duplicates, {"plat": frozenset({"1", "3"})})
        self.assertIn("left out        : 2 (--blessed-duplicates skip)", out)
        # Without the policy, the configs the run left out are missing.
        code, out = self.main("--check-golden")
        self.assertEqual(code, 1)
        self.assertIn("MISSING (gone)  : 2", out)

    def test_only_checks_the_duplicates_of_the_families_that_have_them(self):
        self.current = {"plat": {"1": "a", "3": "b"}}
        code, out = self.main("--check-golden", "--blessed-duplicates", "only")
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("GOLDEN OK"), 1)
        self.current = {"plat": {"1": "a", "3": "changed"}}
        code, out = self.main("--check-golden", "--blessed-duplicates", "only")
        self.assertEqual(code, 1)
        self.assertIn("plat[3]", out)

    def test_only_with_no_duplicate_in_scope_checks_nothing_and_passes(self):
        code, out = self.main(
            "--check-golden", "--blessed-duplicates", "only", "--only", "libfam"
        )
        self.assertEqual(code, 0, out)
        self.assertIn("no blessed duplicates in scope; nothing to check", out)
        # A typo in --only still fails, as it does without the policy.
        code, out = self.main(
            "--check-golden", "--blessed-duplicates", "only", "--only", "typo"
        )
        self.assertEqual(code, 1)
        self.assertIn("NO_FAMILIES", out)

    def test_the_policy_needs_a_python_only_ll_check(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
            self.main("--record-golden", "--blessed-duplicates", "skip")
        self.assertIn(
            "--blessed-duplicates failed - --blessed-duplicates=skip, expected "
            "--python-only --check-golden --mode ll",
            errors.getvalue(),
        )


class TestConfigSelection(unittest.TestCase):
    """A config is a blessed duplicate only when its hash at every flavor is a
    lower config's; the selection splits each family's configs by policy."""

    def test_a_config_equal_at_one_flavor_only_is_not_a_duplicate(self):
        with TemporaryDirectory() as tmp:
            golden = Path(tmp) / "llvm_gfx_all.json"
            store = run_diff.GoldenStore()
            store.record(run_diff.LL, "llvm20", {"fam": {"0": "x", "1": "x", "2": "x"}})
            store.record(run_diff.LL, "llvm24", {"fam": {"0": "y", "1": "z", "2": "y"}})
            store.save(golden)
            duplicates = run_diff.blessed_duplicate_configs(
                {golden: {"fam"}}, ["llvm20", "llvm24"]
            )
        self.assertEqual(duplicates, {"fam": frozenset({"2"})})

    def test_a_config_not_blessed_at_a_flavor_is_not_a_duplicate(self):
        with TemporaryDirectory() as tmp:
            golden = Path(tmp) / "llvm_gfx_all.json"
            store = run_diff.GoldenStore()
            store.record(run_diff.LL, "llvm20", {"fam": {"0": "x"}})
            store.record(run_diff.LL, "llvm24", {"fam": {"0": "y", "1": "z", "2": "z"}})
            store.save(golden)
            duplicates = run_diff.blessed_duplicate_configs(
                {golden: {"fam"}}, ["llvm20", "llvm24"]
            )
        self.assertEqual(duplicates, {})

    def test_each_policy_chunks_its_configs(self):
        duplicates = {"fam": frozenset({"1", "3"})}
        limit = run_diff.config_limit("fam")
        skip = run_diff.ConfigSelection(run_diff.BlessedDuplicates.SKIP, duplicates)
        self.assertEqual(
            skip.chunks("fam", 4), [[i for i in range(limit) if i not in (1, 3)]]
        )
        only = run_diff.ConfigSelection(run_diff.BlessedDuplicates.ONLY, duplicates)
        self.assertEqual(only.chunks("fam", 4), [[1, 3]])
        self.assertEqual(only.chunks("other", 4), [])
        self.assertEqual(run_diff.EVERY_CONFIG.chunks("fam", 4), [range(limit)])

    def test_skip_drops_a_chunk_that_holds_only_duplicates(self):
        limit = run_diff.config_limit("fam")
        size = run_diff.CONFIGS_PER_PROCESS
        # Two processes; every config of the second one is a duplicate.
        odd = frozenset(str(i) for i in range(1, limit, 2))
        skip = run_diff.ConfigSelection(run_diff.BlessedDuplicates.SKIP, {"fam": odd})
        self.assertEqual(skip.chunks("fam", 2 * size), [list(range(0, limit, 2))])

    def test_a_policy_that_is_not_a_blessed_duplicates_value_is_refused(self):
        with self.assertRaisesRegex(
            TypeError,
            r"ConfigSelection failed - policy='skip', expected a BlessedDuplicates",
        ):
            run_diff.ConfigSelection("skip")


class TestGoldenRoutingGates(GoldenGateTree):
    """The golden step routes each family to the file beside its emitters."""

    def test_a_fixture_family_routes_by_its_emitter_directory(self):
        self.assertEqual(
            run_diff.find_families(python_only=True),
            [("plat", self.parity), ("libfam", self.lib_parity)],
        )
        self.assertEqual(run_diff.golden_file_for(self.parity), self.golden)
        self.assertEqual(run_diff.golden_file_for(self.lib_parity), self.lib_golden)

    def test_each_family_checked_in_its_home_is_golden_ok(self):
        self.bless(self.golden, {"plat": {"0": "p0"}})
        self.bless(self.lib_golden, {"libfam": {"0": "l0"}})
        code, out = self.main("--check-golden")
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("GOLDEN OK"), 2)
        self.assertIn(str(self.lib_golden), out)

    def test_a_library_change_fails_against_the_library_golden(self):
        self.bless(self.golden, {"plat": {"0": "p0"}})
        self.bless(self.lib_golden, {"libfam": {"0": "old"}})
        code, out = self.main("--check-golden")
        self.assertEqual(code, 1)
        self.assertIn("GOLDEN MISMATCH", out)

    def test_excluding_one_family_does_not_hide_a_missing_emitter(self):
        (self.lib_parity / "in_standard_emit.py").touch()
        self.current["in_standard"] = {"0": "new"}
        self.bless(self.golden, {"plat": self.current["plat"]})
        blessed = {"libfam": self.current["libfam"], "in_standard": {"0": "old"}}
        self.bless(self.lib_golden, blessed)
        args = ("--check-golden", "--exclude", "in_standard")
        code, out = self.main(*args)
        self.assertEqual(code, 0, out)

        # A different family's emitter disappeared, but its golden still exists.
        self.bless(self.lib_golden, {**blessed, "gone": {"0": "c"}})
        code, out = self.main(*args)
        self.assertEqual(code, 1, out)
        self.assertIn("gone[0]", out)
        self.assertNotIn("in_standard[0]", out)

    def test_a_mismatch_prints_the_rerecord_command_for_its_families(self):
        self.bless(self.golden, {"plat": {"0": "p0"}})
        self.bless(self.lib_golden, {"libfam": {"0": "old"}})
        code, out = self.main("--check-golden")
        self.assertEqual(code, 1)
        self.assertIn(
            "\n    python tools/golden.py rerecord differential --only libfam\n", out
        )

    def test_a_hash_edited_without_a_rerecord_is_a_stale_fingerprint(self):
        self.bless(self.golden, {"plat": {"0": "p0"}})
        self.bless(self.lib_golden, {"libfam": {"0": "l0"}})
        # A hand edit, or a merge that took one side's hashes: the hashes match
        # the emitters, but not the fingerprint the record wrote.
        document = json.loads(self.golden.read_text())
        document["ll"]["llvm23"]["plat"]["1"] = "merged"
        self.golden.write_text(json.dumps(document))
        code, out = self.main("--check-golden")
        self.assertEqual(code, 1)
        self.assertIn(f"GOLDEN FINGERPRINT STALE ({self.golden}): plat\n", out)
        self.assertIn("python tools/golden.py rerecord differential --only plat", out)

    def test_a_family_blessed_in_both_files_is_a_conflict(self):
        # Reported even when the run leaves that family out: a second library
        # family keeps both files in the check.
        (self.lib_parity / "libfam2_emit.py").write_text("")
        self.current["libfam2"] = {"0": "m0"}
        self.bless(self.golden, {"plat": {"0": "p0"}, "libfam": {"0": "l0"}})
        self.bless(self.lib_golden, {"libfam": {"0": "l0"}, "libfam2": {"0": "m0"}})
        for extra in ((), ("--exclude", "libfam")):
            with self.subTest(extra=extra):
                code, out = self.main("--check-golden", *extra)
                self.assertEqual(code, 1)
                self.assertIn(
                    "GOLDEN CONFLICT: blessed in two golden files: libfam\n", out
                )
                self.assertNotIn("GOLDEN OK", out)

    def test_a_library_family_blessed_only_in_the_platform_file_fails(self):
        self.bless(self.golden, {"plat": {"0": "p0"}, "libfam": {"0": "l0"}})
        for extra in ((), ("--only", "libfam")):
            with self.subTest(extra=extra):
                code, out = self.main("--check-golden", *extra)
                self.assertEqual(code, 1)
                self.assertIn("GOLDEN MISROUTED", out)
                self.assertIn("libfam", out)
                self.assertNotIn("GOLDEN OK", out)

    def test_routing_every_family_to_the_platform_golden_fails(self):
        self.bless(self.golden, {"plat": {"0": "p0"}})
        self.bless(self.lib_golden, {"libfam": {"0": "l0"}})
        with mock.patch.object(run_diff, "golden_file_for", return_value=self.golden):
            code, out = self.main("--check-golden")
        self.assertEqual(code, 1)
        self.assertIn("GOLDEN MISROUTED", out)
        self.assertNotIn("GOLDEN OK", out)

    def test_an_explicit_golden_file_takes_every_family(self):
        explicit = self.golden.parent.parent / "explicit.json"
        self.bless(explicit, self.current)
        self.bless(self.golden, {"libfam": {"0": "l0"}})  # not consulted
        code, out = self.main("--check-golden", "--golden-file", str(explicit))
        self.assertEqual(code, 0, out)

    def test_a_record_writes_each_family_into_its_home(self):
        code, out = self.main("--record-golden")
        self.assertEqual(code, 0, out)
        for path, expected in (
            (self.golden, {"plat": {"0": "p0"}}),
            (self.lib_golden, {"libfam": {"0": "l0"}}),
        ):
            section = run_diff.GoldenStore.load(path).section(run_diff.LL, "llvm23")
            self.assertEqual(section, expected)


class TestShardedGoldenCheck(GoldenGateTree):
    """A golden check with the gtest shard flag checks only its CI shard's
    families: the shards of one run check every family exactly once."""

    SHARDS = 4

    def setUp(self):
        super().setUp()
        # Enough families that every one of the four shards owns some.
        for index in range(12):
            name = f"plat{index}"
            (self.parity / f"{name}_emit.py").write_text("")
            self.current[name] = {"0": f"{name}-0"}
        self.ran: list[set[str]] = []

    def main(self, step, *extra, shard=None):
        """main() under a clean environment holding only the gtest pair for
        ``shard`` (none when ``shard`` is None); records the families run."""
        cleared = {name: "" for name in ci_shard.CHILD_ENV_EXCLUDED}
        if shard is not None:
            cleared[ci_shard.GTEST_INDEX_ENV] = str(shard)
            cleared[ci_shard.GTEST_TOTAL_ENV] = str(self.SHARDS)
        with mock.patch.dict(os.environ, cleared):
            return super().main(step, *extra)

    def reference_families(self, fams, *rest):
        self.ran.append({name for name, _ in fams})
        return super().reference_families(fams, *rest)

    def bless_all(self):
        self.bless(
            self.golden, {n: v for n, v in self.current.items() if n != "libfam"}
        )
        self.bless(self.lib_golden, {"libfam": self.current["libfam"]})

    def owner(self, family):
        [owner] = [
            index
            for index in range(self.SHARDS)
            if ci_shard.Shard(f"{index}/{self.SHARDS}").owns(family)
        ]
        return owner

    def test_the_shards_of_a_run_check_each_family_once(self):
        self.bless_all()
        for index in range(self.SHARDS):
            code, out = self.main(
                "--check-golden", ci_shard.ACTIVATION_FLAG, shard=index
            )
            self.assertEqual(code, 0, out)
            self.assertIn(f"rocke-ctest-shard: {index}/{self.SHARDS} (GTEST", out)
        self.assertTrue(all(self.ran), self.ran)
        self.assertEqual(set().union(*self.ran), set(self.current))
        self.assertEqual(sum(map(len, self.ran)), len(self.current))

    def test_a_drift_fails_only_the_shard_that_owns_its_family(self):
        self.bless_all()
        self.current["plat3"] = {"0": "drifted"}
        failed = [
            index
            for index in range(self.SHARDS)
            if self.main("--check-golden", ci_shard.ACTIVATION_FLAG, shard=index)[0]
        ]
        self.assertEqual(failed, [self.owner("plat3")])

    def test_a_blessed_family_without_an_emitter_is_missing_in_one_shard(self):
        self.bless_all()
        store = run_diff.GoldenStore.load(self.golden)
        store.record(run_diff.LL, "llvm23", {"gone": {"0": "g0"}}, families=["gone"])
        store.save(self.golden)
        outcomes = [
            self.main("--check-golden", ci_shard.ACTIVATION_FLAG, shard=index)
            for index in range(self.SHARDS)
        ]
        missing = [index for index, (_, out) in enumerate(outcomes) if "gone[0]" in out]
        self.assertEqual(missing, [self.owner("gone")])
        self.assertEqual(outcomes[self.owner("gone")][0], 1)

    def test_without_the_shard_variables_the_flag_checks_every_family(self):
        self.bless_all()
        code, out = self.main("--check-golden", ci_shard.ACTIVATION_FLAG)
        self.assertEqual(code, 0, out)
        self.assertIn("rocke-ctest-shard: off", out)
        self.assertEqual(self.ran, [set(self.current)])

    def test_the_shard_variables_alone_do_not_shard_a_check(self):
        self.bless_all()
        code, out = self.main("--check-golden", shard=1)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.ran, [set(self.current)])

    def test_the_key_listing_names_each_blessed_config_by_its_family(self):
        self.current["plat0"] = {"0": "plat0-0", "1": "plat0-1"}
        self.bless_all()
        listing_path = self.golden.parent.parent / "keys.json"
        code, out = self.main(
            "--check-golden",
            ci_shard.ACTIVATION_FLAG,
            ci_shard.LIST_KEYS_FLAG,
            str(listing_path),
            shard=1,
        )
        self.assertEqual(code, 0, out)
        self.assertEqual(self.ran, [])
        listing = ci_shard.ShardKeyListing.read(listing_path)
        expected = {
            f"{name}/llvm23/{config}": name
            for name, configs in self.current.items()
            for config in configs
        }
        self.assertEqual(dict(listing.key_of_case), expected)
        self.assertEqual(
            sorted(case for case, key in expected.items() if key == "plat0"),
            ["plat0/llvm23/0", "plat0/llvm23/1"],
        )

    def test_a_listing_with_every_family_excluded_lists_no_case(self):
        self.bless_all()
        listing_path = self.golden.parent.parent / "keys.json"
        excluded = ",".join(self.current)
        code, out = self.main(
            "--check-golden",
            "--exclude",
            excluded,
            ci_shard.ACTIVATION_FLAG,
            ci_shard.LIST_KEYS_FLAG,
            str(listing_path),
        )
        self.assertEqual(code, 0, out)
        self.assertEqual(ci_shard.ShardKeyListing.read(listing_path).key_of_case, {})

    def test_the_key_listing_is_refused_without_the_shard_flag(self):
        refused = self.assertRaises(SystemExit)
        with refused, contextlib.redirect_stderr(io.StringIO()):
            self.main("--check-golden", ci_shard.LIST_KEYS_FLAG, "keys.json")
        self.assertEqual(refused.exception.code, 2)

    def test_the_flag_is_refused_outside_a_python_only_check(self):
        refused = self.assertRaises(SystemExit)
        with refused, contextlib.redirect_stderr(io.StringIO()):
            self.main("--record-golden", ci_shard.ACTIVATION_FLAG, shard=0)
        self.assertEqual(refused.exception.code, 2)


class TestUnblessedConfigs(GoldenGateTree):
    """Output with no blessed hash is checked by nothing, so it fails."""

    def test_an_unblessed_config_fails_with_its_rerecord_command(self):
        self.bless(self.golden, {"plat": {"0": "p0"}})
        self.bless(self.lib_golden, {"libfam": {"0": "l0"}})
        self.current["libfam"] = {"0": "l0", "1": "l1"}
        code, out = self.main("--check-golden")
        self.assertEqual(code, 1)
        self.assertIn("GOLDEN UNBLESSED", out)
        self.assertIn("    libfam[1]\n", out)
        self.assertIn(
            "\n    python tools/golden.py rerecord differential --only libfam\n", out
        )
