# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for compare_forwarding_runs.py.

The comparator is the only thing that can turn a forwarding divergence into a
red build, so the cases worth covering are the ones where it could report
agreement that is not there: a name that appears twice in a run, an XML that a
crashed replay left half-written, a pair of reports left over from an earlier
build, and two runs that skipped everything. Comparing two well-formed, agreeing
files only ever exercises the passing path.

The known-divergence list is covered from the same angle: that it tolerates only
the divergence it names and only on the devices it names, that a line which has
stopped matching fails rather than lingering, and that tolerating one is said out
loud instead of reported as a clean pass.

Written against the standard library's unittest rather than pytest: this runs as
a ctest entry in a wrapper-enabled build, and nothing provisions pytest for a
machine that builds MIOpen.

Everything here works on string fixtures, so no build, toolchain or GPU is
needed:

    python3 -m unittest test_compare_forwarding_runs
"""

import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

# Colocated with the script under test, so the module also runs under a bare
# `python3 -m unittest` from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_forwarding_runs as cmp  # noqa: E402


def suite(*cases, device="gfx942"):
    """Build a JUnit document from (name, status) pairs, statuses as gtest emits them.

    "skipped" is a DISABLED_ test, which gtest never starts. "gtest_skipped" is a
    test that started and called GTEST_SKIP(), which gtest records as run.

    A case may carry a third element, a dict of recorded properties, written the
    way gtest writes them: a properties element inside the testcase.

    The device goes in a properties element under testsuites, as gtest writes a
    property recorded outside any test. None leaves it out.
    """
    body = []
    if device is not None:
        body.append(
            '<properties><property name="forwarding_parity_device" value="{}"/>'
            "</properties>".format(device)
        )
    for case in cases:
        name, status = case[0], case[1]
        inner = ""
        if len(case) > 2:
            inner = "<properties>{}</properties>".format(
                "".join(
                    '<property name="{}" value="{}"/>'.format(key, value)
                    for key, value in sorted(case[2].items())
                )
            )
        attrs = ""
        if status == "failed":
            inner += '<failure message="x"/>'
        elif status == "skipped":
            attrs = ' status="notrun"'
        elif status == "gtest_skipped":
            attrs = ' status="run" result="skipped"'
            inner += '<skipped message="x"/>'
        body.append(
            '<testcase name="{}" classname="Shim"{}>{}</testcase>'.format(
                name, attrs, inner
            )
        )
    return '<?xml version="1.0"?><testsuites>{}</testsuites>'.format("".join(body))


SERVED = ("A", "passed", {"parity_served_case": "true"})
DECLINED = ("A", "passed", {"parity_served_case": "false"})
KNOWN_LINE = (
    "Shim.A | gfx942 | passed[parity_served_case=true] | passed[parity_served_case=false] "
    "| the forwarded path cannot express this problem"
)
OTHER_ARCH_LINE = KNOWN_LINE.replace("gfx942", "gfx90a")


def aged(path, seconds):
    """Backdate a file, so freshness can be tested without waiting for the clock."""
    stamp = os.path.getmtime(path) - seconds
    os.utime(path, (stamp, stamp))
    return path


class ComparatorTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp_path = Path(holder.name)

    def write(self, name, text):
        path = self.tmp_path / name
        path.write_text(text)
        return str(path)

    def compare(self, disabled_xml, enabled_xml, newer_than=None, known=None):
        """Run the comparator on two fixtures, returning (exit code, stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cmp.main(
                self.write("disabled.xml", disabled_xml),
                self.write("enabled.xml", enabled_xml),
                newer_than,
                self.write("known.txt", known) if known is not None else None,
            )
        return rc, out.getvalue(), err.getvalue()

    def test_identical_runs_agree(self):
        xml = suite(("A", "passed"), ("B", "skipped"))
        rc, out, _ = self.compare(xml, xml)
        self.assertEqual(rc, 0)
        self.assertIn("2 tests identical", out)

    def test_status_divergence_is_reported(self):
        rc, _, err = self.compare(suite(("A", "passed")), suite(("A", "failed")))
        self.assertEqual(rc, 1)
        self.assertIn("disabled=passed enabled=failed", err)

    def test_test_only_in_disabled_run_is_reported(self):
        rc, _, err = self.compare(
            suite(("A", "passed"), ("B", "passed")), suite(("A", "passed"))
        )
        self.assertEqual(rc, 1)
        self.assertIn("only in disabled run: Shim.B", err)

    def test_test_only_in_enabled_run_is_reported(self):
        rc, _, err = self.compare(
            suite(("A", "passed")), suite(("A", "passed"), ("B", "passed"))
        )
        self.assertEqual(rc, 1)
        self.assertIn("only in enabled run: Shim.B", err)

    def test_duplicate_name_divergence_is_not_collapsed(self):
        # Same name twice in each run, disagreeing on one of the two. Keyed by name
        # alone, the second entry would overwrite the first and the two runs would
        # look identical.
        rc, _, err = self.compare(
            suite(("A", "passed"), ("A", "passed")),
            suite(("A", "passed"), ("A", "failed")),
        )
        self.assertEqual(rc, 1)
        self.assertIn("2 entries", err)
        self.assertIn("failed", err)

    def test_duplicate_name_agreement_still_passes(self):
        # Emission order is not part of the claim, so the same outcomes in the other
        # order are agreement, not a divergence.
        rc, _, _ = self.compare(
            suite(("A", "passed"), ("A", "failed")),
            suite(("A", "failed"), ("A", "passed")),
        )
        self.assertEqual(rc, 0)

    def test_truncated_xml_gives_a_diagnostic_not_a_traceback(self):
        good = suite(("A", "passed"))
        rc, _, err = self.compare(good, good[: len(good) // 2])
        self.assertEqual(rc, 1)
        self.assertIn("not well-formed XML", err)
        self.assertIn("crashed partway", err)

    def test_two_empty_runs_do_not_pass(self):
        empty = suite()
        rc, _, err = self.compare(empty, empty)
        self.assertEqual(rc, 1)
        self.assertIn("neither run executed a test", err)

    def test_two_all_skipped_runs_do_not_pass(self):
        # Non-empty and identical, so every other check here is satisfied. Nothing ran,
        # so the agreement says nothing about forwarding.
        skipped = suite(("A", "skipped"), ("B", "skipped"))
        rc, _, err = self.compare(skipped, skipped)
        self.assertEqual(rc, 1)
        self.assertIn("neither run executed a test", err)

    def test_gtest_skip_counts_as_skipped(self):
        xml = suite(("A", "passed"), ("B", "gtest_skipped"))
        rc, out, _ = self.compare(xml, xml)
        self.assertEqual(rc, 0)
        self.assertIn("1 executed, 1 skipped", out)

    def test_two_all_gtest_skip_runs_do_not_pass(self):
        # What a GPU-less machine produces: every test starts, finds no device and
        # calls GTEST_SKIP(). gtest marks these run, so only result= says otherwise.
        skipped = suite(("A", "gtest_skipped"), ("B", "gtest_skipped"))
        rc, _, err = self.compare(skipped, skipped)
        self.assertEqual(rc, 1)
        self.assertIn("neither run executed a test", err)

    def test_gtest_skip_in_one_run_only_is_reported(self):
        rc, _, err = self.compare(
            suite(("A", "passed"), ("B", "passed")),
            suite(("A", "passed"), ("B", "gtest_skipped")),
        )
        self.assertEqual(rc, 1)
        self.assertIn("disabled=passed enabled=skipped", err)

    def test_one_executed_test_is_enough(self):
        xml = suite(("A", "passed"), ("B", "skipped"))
        rc, out, _ = self.compare(xml, xml)
        self.assertEqual(rc, 0)
        self.assertIn("1 executed, 1 skipped", out)

    def test_a_missing_report_is_not_agreement(self):
        disabled = self.write("disabled.xml", suite(("A", "passed")))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cmp.main(disabled, str(self.tmp_path / "never_written.xml"))
        self.assertEqual(rc, 1)
        self.assertIn("did not run", err.getvalue())

    def test_reports_older_than_the_binary_are_rejected(self):
        # The harness's worst failure mode: both files are well-formed and agree, but
        # they are the previous build's output and neither replay ran this time.
        xml = suite(("A", "passed"))
        binary = self.tmp_path / "miopen_gtest"
        binary.touch()
        rc, _, _ = self.compare(xml, xml, newer_than=str(binary))
        self.assertEqual(rc, 0, "a report written after the binary is current")

        aged(self.tmp_path / "disabled.xml", 60)
        aged(self.tmp_path / "enabled.xml", 60)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cmp.main(
                str(self.tmp_path / "disabled.xml"),
                str(self.tmp_path / "enabled.xml"),
                str(binary),
            )
        self.assertEqual(rc, 1)
        self.assertIn("left over from an earlier build", err.getvalue())

    def test_serving_a_case_and_declining_it_is_a_divergence(self):
        # Both runs pass. The difference is that one computed a result and the other was
        # told the problem could not be expressed, which is what the recorded property
        # carries and what the bare verdicts throw away.
        rc, _, err = self.compare(suite(SERVED), suite(DECLINED))
        self.assertEqual(rc, 1)
        self.assertIn("parity_served_case=true", err)
        self.assertIn("parity_served_case=false", err)

    def test_a_property_written_as_an_attribute_is_also_read(self):
        # Older gtest releases write recorded properties as attributes on the testcase
        # rather than as children of it. Reading only one shape would mean a gtest
        # update silently dropping the distinction the property carries.
        as_attribute = (
            '<?xml version="1.0"?><testsuites><testcase name="A" classname="Shim" '
            'parity_served_case="{}"/></testsuites>'
        )
        rc, _, err = self.compare(
            as_attribute.format("true"), as_attribute.format("false")
        )
        self.assertEqual(rc, 1)
        self.assertIn("parity_served_case=false", err)

    def test_a_listed_divergence_is_tolerated_and_announced(self):
        rc, out, _ = self.compare(suite(SERVED), suite(DECLINED), known=KNOWN_LINE)
        self.assertEqual(rc, 0)
        self.assertIn("1 known divergence tolerated", out)
        self.assertIn("Shim.A", out)
        self.assertIn("cannot express this problem", out)
        # The ordinary success line would read as two modes that agreed.
        self.assertNotIn("tests identical under both modes", out)

    def test_a_listed_divergence_that_stopped_happening_fails(self):
        rc, _, err = self.compare(suite(SERVED), suite(SERVED), known=KNOWN_LINE)
        self.assertEqual(rc, 1)
        self.assertIn("no longer diverges on gfx942", err)
        self.assertIn("update or delete its line", err)

    def test_a_listed_divergence_closed_by_a_native_fix_fails(self):
        # MIOpen fixed its own bug, so the disabled outcome is the one that changed.
        listing = (
            "Shim.A | gfx942 | passed[parity_correct_c=false] | "
            "passed[parity_correct_c=true] | MIOpen reuses the wrong invoker"
        )
        fixed = suite(("A", "passed", {"parity_correct_c": "true"}))
        rc, _, err = self.compare(fixed, fixed, known=listing)
        self.assertEqual(rc, 1)
        self.assertIn("no longer diverges", err)
        self.assertIn("parity_correct_c=true", err)

    def test_a_listed_divergence_declined_in_both_modes_fails_where_it_applies(self):
        rc, _, err = self.compare(suite(DECLINED), suite(DECLINED), known=KNOWN_LINE)
        self.assertEqual(rc, 1)
        self.assertIn("no longer diverges", err)

    def test_a_listed_divergence_declined_in_both_modes_passes_on_another_arch(self):
        # Where MIOpen has no kernel for the case, both modes decline it.
        rc, _, err = self.compare(
            suite(DECLINED), suite(DECLINED), known=OTHER_ARCH_LINE
        )
        self.assertEqual(rc, 0, err)

    def test_a_listed_divergence_skipped_in_both_modes_fails_where_it_applies(self):
        xml = suite(("A", "gtest_skipped"), ("B", "passed"))
        rc, _, err = self.compare(xml, xml, known=KNOWN_LINE)
        self.assertEqual(rc, 1)
        self.assertIn("no longer diverges", err)

    def test_a_listed_divergence_skipped_in_both_modes_passes_on_another_arch(self):
        xml = suite(("A", "gtest_skipped"), ("B", "passed"))
        rc, _, err = self.compare(xml, xml, known=OTHER_ARCH_LINE)
        self.assertEqual(rc, 0, err)

    def test_a_different_divergence_on_a_listed_arch_points_at_the_line(self):
        rc, _, err = self.compare(
            suite(SERVED), suite(("A", "failed")), known=KNOWN_LINE
        )
        self.assertEqual(rc, 1)
        self.assertIn("update or delete that line", err)

    def test_an_entry_for_another_arch_tolerates_nothing_here(self):
        rc, _, err = self.compare(suite(SERVED), suite(DECLINED), known=OTHER_ARCH_LINE)
        self.assertEqual(rc, 1)
        self.assertIn(
            "disabled=passed[parity_served_case=true] "
            "enabled=passed[parity_served_case=false]",
            err,
        )

    def test_an_entry_for_all_archs_applies_on_any_device(self):
        listing = KNOWN_LINE.replace("gfx942", "all")
        rc, out, err = self.compare(
            suite(SERVED, device="gfx1030"),
            suite(DECLINED, device="gfx1030"),
            known=listing,
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("1 known divergence tolerated", out)

    def test_an_entry_listing_several_archs_applies_on_each(self):
        listing = KNOWN_LINE.replace("gfx942", "gfx90a, gfx942")
        rc, _, err = self.compare(suite(SERVED), suite(DECLINED), known=listing)
        self.assertEqual(rc, 0, err)

    def test_a_report_without_a_device_cannot_be_matched_to_the_list(self):
        rc, _, err = self.compare(
            suite(SERVED, device=None), suite(DECLINED, device=None), known=KNOWN_LINE
        )
        self.assertEqual(rc, 1)
        self.assertIn("neither report names the device", err)

    def test_a_report_without_a_device_is_fine_without_a_list(self):
        xml = suite(("A", "passed"), device=None)
        rc, _, err = self.compare(xml, xml)
        self.assertEqual(rc, 0, err)

    def test_replays_on_different_devices_are_rejected(self):
        rc, _, err = self.compare(
            suite(SERVED, device="gfx942"), suite(SERVED, device="gfx90a")
        )
        self.assertEqual(rc, 1)
        self.assertIn("different devices", err)

    def test_a_device_written_as_an_attribute_is_also_read(self):
        # Older gtest releases write a property recorded outside any test as an
        # attribute on testsuites.
        xml = (
            '<?xml version="1.0"?><testsuites forwarding_parity_device="gfx942">'
            '<testcase name="A" classname="Shim"><properties>'
            '<property name="parity_served_case" value="{}"/></properties></testcase>'
            "</testsuites>"
        )
        rc, _, err = self.compare(
            xml.format("true"), xml.format("false"), known=KNOWN_LINE
        )
        self.assertEqual(rc, 0, err)

    def test_a_malformed_arch_field_is_rejected(self):
        for archs in (
            "942",
            "gfx942,",
            "all,gfx942",
            "GFX942",
            "optional",
            "optional,",
        ):
            with self.subTest(archs=archs):
                listing = KNOWN_LINE.replace("gfx942", archs)
                rc, _, err = self.compare(suite(SERVED), suite(DECLINED), known=listing)
                self.assertEqual(rc, 1)
                self.assertIn("archs field", err)

    def test_an_optional_line_is_tolerated_and_announced_when_it_diverges(self):
        listing = KNOWN_LINE.replace("gfx942", "all,optional")
        rc, out, err = self.compare(suite(SERVED), suite(DECLINED), known=listing)
        self.assertEqual(rc, 0, err)
        self.assertIn("1 known divergence tolerated", out)
        self.assertIn("Shim.A [optional]", out)
        self.assertNotIn("did not occur", out)

    def test_an_optional_line_that_did_not_diverge_passes_and_says_so(self):
        # Both modes agree, as on a build without the plugin. The run must pass,
        # and the log must show the listed gap was not open.
        listing = KNOWN_LINE.replace("gfx942", "all,optional")
        rc, out, err = self.compare(suite(DECLINED), suite(DECLINED), known=listing)
        self.assertEqual(rc, 0, err)
        self.assertIn("1 optional known divergence did not occur on gfx942", out)
        self.assertIn("Shim.A", out)
        self.assertIn("parity_served_case=false", out)
        self.assertIn("1 optional known divergence did not occur", out.splitlines()[-1])

    def test_an_optional_line_does_not_tolerate_a_different_divergence(self):
        listing = KNOWN_LINE.replace("gfx942", "all,optional")
        rc, _, err = self.compare(suite(SERVED), suite(("A", "failed")), known=listing)
        self.assertEqual(rc, 1)
        self.assertIn("update or delete that line", err)

    def test_an_optional_line_for_another_arch_is_not_reported_on_this_one(self):
        listing = KNOWN_LINE.replace("gfx942", "gfx90a,optional")
        rc, out, err = self.compare(suite(DECLINED), suite(DECLINED), known=listing)
        self.assertEqual(rc, 0, err)
        self.assertNotIn("did not occur", out)

    def test_a_required_line_and_an_optional_line_for_one_test_each_apply(self):
        # The required line pins the devices where the gap does not depend on the build;
        # the optional line leaves the others loose.
        listing = "\n".join((KNOWN_LINE, KNOWN_LINE.replace("gfx942", "all,optional")))
        cases = (
            ("gfx942", SERVED, DECLINED, 0),
            ("gfx942", DECLINED, DECLINED, 1),
            ("gfx90a", SERVED, DECLINED, 0),
            ("gfx90a", DECLINED, DECLINED, 0),
        )
        for device, disabled, enabled, expected in cases:
            with self.subTest(device=device, diverges=disabled is SERVED):
                rc, _, err = self.compare(
                    suite(disabled, device=device),
                    suite(enabled, device=device),
                    known=listing,
                )
                self.assertEqual(rc, expected, err)

    def test_a_run_with_a_tolerated_and_an_unoccurred_optional_line_reports_both(self):
        listing = "\n".join(
            (
                KNOWN_LINE,
                "Shim.B | all,optional | passed | passed | needs a plugin",
            )
        )
        rc, out, err = self.compare(
            suite(SERVED, ("B", "passed")),
            suite(DECLINED, ("B", "passed")),
            known=listing,
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("1 known divergence tolerated", out)
        self.assertIn("1 optional known divergence did not occur", out)

    def test_a_listed_test_absent_from_the_run_is_not_stale(self):
        # The discrete build registers the harness against several binaries, and only
        # one of them holds any given test. Absence is not a line that has gone stale.
        xml = suite(("B", "passed"))
        rc, _, _ = self.compare(xml, xml, known=KNOWN_LINE)
        self.assertEqual(rc, 0)

    def test_the_list_does_not_suppress_a_divergence_it_does_not_name_exactly(self):
        # Same test, different divergence. A line keyed on the name alone would
        # swallow it.
        rc, _, err = self.compare(
            suite(SERVED), suite(("A", "failed")), known=KNOWN_LINE
        )
        self.assertEqual(rc, 1)
        self.assertIn("disabled=passed[parity_served_case=true] enabled=failed", err)

    def test_a_malformed_list_line_is_not_skipped_over(self):
        rc, _, err = self.compare(
            suite(SERVED), suite(DECLINED), known="Shim.A | gfx942 | passed | failed"
        )
        self.assertEqual(rc, 1)
        self.assertIn("line 1", err)
        self.assertIn("why it is accepted", err)

    def test_comments_and_blank_lines_in_the_list_are_ignored(self):
        listing = "# a comment\n\n{}\n".format(KNOWN_LINE)
        rc, _, _ = self.compare(suite(SERVED), suite(DECLINED), known=listing)
        self.assertEqual(rc, 0)

    def test_a_missing_list_is_not_treated_as_an_empty_one(self):
        # Otherwise an installed tree that shipped the scripts without the list would
        # quietly enforce a stricter check than the one it was configured with.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cmp.main(
                self.write("disabled.xml", suite(SERVED)),
                self.write("enabled.xml", suite(SERVED)),
                None,
                str(self.tmp_path / "no_such_list.txt"),
            )
        self.assertEqual(rc, 1)
        self.assertIn("could not be read", err.getvalue())

    def test_a_missing_newer_than_target_is_rejected(self):
        # Nothing to date the reports against means their freshness is unknown, which
        # is not the same as fresh.
        xml = suite(("A", "passed"))
        rc, _, err = self.compare(
            xml, xml, newer_than=str(self.tmp_path / "no_such_binary")
        )
        self.assertEqual(rc, 1)
        self.assertIn("cannot be shown to be current", err)

    def test_all_skipped_shard_exits_77_when_allowed(self):
        xml = suite(("A", "gtest_skipped"), ("B", "gtest_skipped"))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cmp.main(
                self.write("disabled.xml", xml),
                self.write("enabled.xml", xml),
                allow_all_skipped=True,
            )
        self.assertEqual(rc, cmp.SKIP_RETURN_CODE)
        self.assertIn("skipped identically under both modes", out.getvalue())
        self.assertEqual(err.getvalue(), "")

    def test_zero_reported_tests_still_fails_even_when_all_skipped_allowed(self):
        xml = suite()
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cmp.main(
                self.write("disabled.xml", xml),
                self.write("enabled.xml", xml),
                allow_all_skipped=True,
            )
        self.assertEqual(rc, 1)
        self.assertIn("neither run executed a test", err.getvalue())

    def test_skipped_vs_passed_still_fails_even_when_all_skipped_allowed(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cmp.main(
                self.write("disabled.xml", suite(("A", "gtest_skipped"))),
                self.write("enabled.xml", suite(("A", "passed"))),
                allow_all_skipped=True,
            )
        self.assertEqual(rc, 1)
        self.assertIn("disabled=skipped enabled=passed", err.getvalue())

    def test_suppressed_only_xml_fails_even_when_all_skipped_allowed(self):
        suppressed = (
            '<testsuites><testsuite name="S">'
            '<testcase classname="S" name="DISABLED_A" status="notrun" result="suppressed"/>'
            "</testsuite></testsuites>"
        )
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cmp.main(
                self.write("disabled.xml", suppressed),
                self.write("enabled.xml", suppressed),
                allow_all_skipped=True,
            )
        self.assertEqual(rc, 1)
        self.assertIn("neither run executed a test", err.getvalue())

    def test_skipped_with_parity_property_is_not_counted_as_executed(self):
        skipped_with_prop = (
            '<testsuites><testsuite name="S">'
            '<testcase classname="S" name="A" status="run" result="skipped">'
            '<properties><property name="parity_x" value="y"/></properties>'
            "<skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc_unsharded = cmp.main(
                self.write("d1.xml", skipped_with_prop),
                self.write("e1.xml", skipped_with_prop),
                allow_all_skipped=False,
            )
        self.assertEqual(rc_unsharded, 1)
        self.assertIn("neither run executed a test", err.getvalue())

        out2, err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
            rc_sharded = cmp.main(
                self.write("d2.xml", skipped_with_prop),
                self.write("e2.xml", skipped_with_prop),
                allow_all_skipped=True,
            )
        self.assertEqual(rc_sharded, cmp.SKIP_RETURN_CODE)

    def test_swapped_runtime_skip_and_suppressed_fails_even_when_all_skipped_allowed(
        self,
    ):
        disabled_xml = (
            '<testsuites><testsuite name="S">'
            '<testcase classname="S" name="A" status="run" result="skipped"><skipped/></testcase>'
            '<testcase classname="S" name="B" status="notrun" result="suppressed"/>'
            "</testsuite></testsuites>"
        )
        enabled_xml = (
            '<testsuites><testsuite name="S">'
            '<testcase classname="S" name="A" status="notrun" result="suppressed"/>'
            '<testcase classname="S" name="B" status="run" result="skipped"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cmp.main(
                self.write("swap_d.xml", disabled_xml),
                self.write("swap_e.xml", enabled_xml),
                allow_all_skipped=True,
            )
        self.assertEqual(rc, 1)
        self.assertIn("S.A", err.getvalue())
        self.assertIn("S.B", err.getvalue())
        self.assertIn("suppressed vs runtime-skipped mismatch", err.getvalue())


GTEST_DIR = Path(__file__).resolve().parents[1] / "test" / "gtest"


@unittest.skipUnless(GTEST_DIR.is_dir(), "the gtest sources are not beside the scripts")
class CommittedListTest(unittest.TestCase):
    """The list that ships, not a fixture: nothing else reads it before a GPU parity run."""

    def test_every_line_parses(self):
        known = cmp.load_known_divergences(
            GTEST_DIR / "known_forwarding_divergences.txt"
        )
        self.assertTrue(known)

    def test_every_line_names_a_test_that_exists(self):
        """A renamed or misspelled test leaves its line matching nothing, silently."""
        sources = "".join(
            path.read_text(encoding="utf-8", errors="replace")
            for path in GTEST_DIR.glob("*.cpp")
        )
        known = cmp.load_known_divergences(
            GTEST_DIR / "known_forwarding_divergences.txt"
        )
        for entry in known:
            suite_name, test_name = entry.name.split(".", 1)
            declared = re.search(
                r"\bTEST(?:_F|_P)?\(\s*{}\s*,\s*{}\s*\)".format(
                    re.escape(suite_name), re.escape(test_name)
                ),
                sources,
            )
            self.assertTrue(declared, entry.name)


if __name__ == "__main__":
    unittest.main()
