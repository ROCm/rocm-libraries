# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/test_results.py, the test results interface, with two made-up sources: the setting read, each check
answered by the source that serves it, a check moved from one source to another by the setting alone, a check the
setting names that its source left unanswered, no source set, and a source no plug-in adds.
"""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib import extensions, test_results  # noqa: E402
from rkmon_lib.test_results import FAIL, NOT_RUN, PASS, PENDING, Result  # noqa: E402


def result(gate, headline, by):
    return Result(gate, headline, {"ran": 1}, [f"from {by}"], [])


class Fake:
    """A made-up source: its answers per check, and each question it was asked."""

    def __init__(self, name, checks):
        self.name, self.checks, self.asked = name, checks, []

    def results(self, cfg, store, head, base_ref):
        self.asked.append((head, base_ref))
        return {c: result(g, g, self.name) for c, g in self.checks.items()}


def cfg_with(default=None, sources=None):
    setting = {}
    if default is not None:
        setting["default_source"] = default
    if sources is not None:
        setting["sources"] = sources
    return {"test_results": setting}


class Interface(unittest.TestCase):
    def setUp(self):
        self.one = Fake("fake_one", {"test runs": PASS, "tiles": FAIL})
        self.two = Fake("fake_two", {"tiles": PASS, "extra": FAIL})
        for fake in (self.one, self.two):
            extensions.add("sources", fake.name, test_results.Source(fake.results))
            self.addCleanup(extensions.remove, "sources", fake.name)

    def answer(self, cfg):
        return test_results.answer(cfg, None, "h" * 40, "develop")


class TestSetting(Interface):
    def test_the_setting(self):
        self.assertEqual(test_results.SETTING, "test_results")
        cfg = cfg_with("fake_one", {"tiles": "fake_two"})
        self.assertEqual(test_results.chosen(cfg), ("fake_one", {"tiles": "fake_two"}))
        self.assertTrue(test_results.enabled(cfg))
        self.assertEqual(test_results.source_of(cfg, "tiles"), "fake_two")
        self.assertEqual(test_results.source_of(cfg, "test runs"), "fake_one")
        self.assertEqual(test_results.problems(cfg), [])

    def test_unset(self):
        for cfg in ({}, cfg_with(), cfg_with(None, {}), {"test_results": None}):
            self.assertEqual(test_results.chosen(cfg), (None, {}))
            self.assertFalse(test_results.enabled(cfg))
            self.assertIsNone(test_results.source_of(cfg, "tiles"))
            self.assertEqual(self.answer(cfg), {})
        self.assertEqual(self.one.asked + self.two.asked, [])

    def test_sources_alone(self):
        cfg = cfg_with(None, {"tiles": "fake_two"})
        self.assertTrue(test_results.enabled(cfg))
        self.assertIsNone(test_results.source_of(cfg, "test runs"))
        self.assertEqual(self.answer(cfg), {"tiles": result(PASS, PASS, "fake_two")})

    def test_problems(self):
        self.assertEqual(test_results.problems({}), [])
        self.assertEqual(
            test_results.problems({"test_results": ["fake_one"]}),
            ["test_results: should be a map"],
        )
        self.assertEqual(
            test_results.problems(
                {"test_results": {"default_source": "fake_one", "sources": "x"}}
            ),
            ["test_results.sources: should be a map of check to source"],
        )
        self.assertEqual(
            test_results.problems(cfg_with("nowhere", {"tiles": "elsewhere"})),
            [
                "test_results.default_source: nowhere is no test results source this monitor has",
                "test_results.sources.tiles: elsewhere is no test results source this monitor has",
            ],
        )


class TestAnswer(Interface):
    def test_each_check_from_the_source_that_serves_it(self):
        got = self.answer(cfg_with("fake_one", {"tiles": "fake_two"}))
        self.assertEqual(
            got,
            {
                "test runs": result(PASS, PASS, "fake_one"),
                "tiles": result(PASS, PASS, "fake_two"),
            },
        )
        self.assertEqual(self.one.asked, [("h" * 40, "develop")])
        self.assertEqual(self.two.asked, [("h" * 40, "develop")])

    def test_a_check_moved_between_sources_by_the_setting_alone(self):
        first = self.answer(cfg_with("fake_one"))
        self.assertEqual(first["tiles"], result(FAIL, FAIL, "fake_one"))
        self.assertNotIn("extra", first)
        moved = self.answer(cfg_with("fake_one", {"tiles": "fake_two"}))
        self.assertEqual(moved["tiles"], result(PASS, PASS, "fake_two"))
        back = self.answer(cfg_with("fake_two", {"tiles": "fake_one"}))
        self.assertEqual(
            back,
            {
                "tiles": result(FAIL, FAIL, "fake_one"),
                "extra": result(FAIL, FAIL, "fake_two"),
            },
        )

    def test_a_named_check_with_no_answer_is_pending_not_run(self):
        got = self.answer(cfg_with("fake_one", {"lint": "fake_two", "docs": "nowhere"}))
        self.assertEqual(got["lint"], Result(PENDING, NOT_RUN, {}, [], []))
        self.assertEqual(got["docs"], Result(PENDING, NOT_RUN, {}, [], []))
        self.assertEqual(got["test runs"], result(PASS, PASS, "fake_one"))

    def test_a_default_no_plugin_adds_answers_nothing(self):
        self.assertEqual(self.answer(cfg_with("nowhere")), {})


if __name__ == "__main__":
    unittest.main()
