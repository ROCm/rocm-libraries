# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Daily schedules in the monitor's time zone (rkmon_lib/schedule.py): the zone the setting names, UTC when it is
blank or unknown (a configuration problem); a time the clocks jump over falls at the first minute after the jump; a
time that happens twice falls once; "today" is the zone's day; a window drops a run missed by more.
"""

import datetime as dt
import os
import pathlib
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rkmon_lib import config, schedule  # noqa: E402

TORONTO = schedule.zone({"time_zone": "America/Toronto"})
UTC = dt.timezone.utc


def utc(text: str) -> dt.datetime:
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M").replace(tzinfo=UTC)


class TestZone(unittest.TestCase):
    def test_the_setting_names_the_zone(self):
        self.assertEqual(
            schedule.zone_name({"time_zone": "America/Toronto"}), "America/Toronto"
        )
        self.assertEqual(str(TORONTO), "America/Toronto")

    def test_blank_is_utc_whatever_the_machine_says(self):
        with mock.patch.dict(os.environ, {"TZ": "Asia/Tokyo"}):
            self.assertIs(schedule.zone({"time_zone": ""}), UTC)
            self.assertIs(schedule.zone({}), UTC)
            self.assertEqual(schedule.zone_name({"time_zone": None}), "UTC")

    def test_an_unknown_name_runs_on_utc_and_is_a_configuration_problem(self):
        cfg = {"time_zone": "America/Torronto"}
        self.assertIs(schedule.zone(cfg), UTC)
        self.assertIn("no time zone", schedule.zone_problem("America/Torronto"))
        self.assertEqual(schedule.zone_problem("Europe/Paris"), "")
        self.assertEqual(schedule.zone_problem(""), "")
        for local in ("localtime", "LOCALTIME"):
            self.assertIn("not one zone", schedule.zone_problem(local))
            self.assertIs(schedule.zone({"time_zone": local}), UTC)
        found = [p for p in config.problems(cfg) if "time_zone" in p]
        self.assertEqual(len(found), 1, config.problems(cfg))
        self.assertIn("monitor.time_zone", found[0])

    def test_the_hosts_zone_is_what_setup_suggests(self):
        with mock.patch.dict(os.environ, {"TZ": ":Europe/Paris"}):
            self.assertEqual(schedule.host_zone_name(), "Europe/Paris")
        with mock.patch.dict(os.environ, {"TZ": "Not/AZone"}), mock.patch.object(
            schedule, "LOCALTIME", pathlib.Path("/nonexistent/zoneinfo/Nowhere")
        ):
            self.assertEqual(schedule.host_zone_name(), "")

    def test_times_of_day(self):
        self.assertEqual(schedule.parse_at("03:00"), dt.time(3, 0))
        self.assertEqual(schedule.parse_at("23:59"), dt.time(23, 59))
        for bad in ("3:00", "24:00", "12:60", "", None, "noon"):
            self.assertTrue(schedule.at_problem(bad), bad)
            with self.assertRaises(ValueError):
                schedule.parse_at(bad)


class TestDaylightSaving(unittest.TestCase):
    """2026 in Toronto: the clocks jump from 02:00 to 03:00 on March 8, and go back from 02:00 to 01:00 on
    November 1."""

    def test_an_ordinary_day(self):
        self.assertEqual(
            schedule.occurrence(dt.date(2026, 1, 15), dt.time(3, 0), TORONTO),
            utc("2026-01-15T08:00"),
        )
        self.assertEqual(
            schedule.occurrence(dt.date(2026, 7, 15), dt.time(3, 0), TORONTO),
            utc("2026-07-15T07:00"),
        )

    def test_a_time_the_clocks_jump_over_falls_at_the_first_minute_after_the_jump(self):
        day = dt.date(2026, 3, 8)
        self.assertEqual(
            schedule.occurrence(day, dt.time(2, 30), TORONTO), utc("2026-03-08T07:00")
        )
        self.assertEqual(
            schedule.occurrence(day, dt.time(2, 0), TORONTO), utc("2026-03-08T07:00")
        )
        self.assertEqual(
            schedule.occurrence(day, dt.time(3, 0), TORONTO), utc("2026-03-08T07:00")
        )
        self.assertEqual(
            schedule.occurrence(day, dt.time(1, 59), TORONTO), utc("2026-03-08T06:59")
        )
        # It runs once that day.
        at = dt.time(2, 30)
        self.assertFalse(
            schedule.due(at, TORONTO, utc("2026-03-07T07:30"), utc("2026-03-08T06:59"))
        )
        self.assertTrue(
            schedule.due(at, TORONTO, utc("2026-03-07T07:30"), utc("2026-03-08T07:00"))
        )
        self.assertFalse(
            schedule.due(at, TORONTO, utc("2026-03-08T07:00"), utc("2026-03-08T20:00"))
        )
        self.assertEqual(
            schedule.next_due(
                at, TORONTO, utc("2026-03-08T07:00"), utc("2026-03-08T20:00")
            ),
            utc("2026-03-09T06:30"),
        )

    def test_a_time_that_happens_twice_falls_once_at_its_first_occurrence(self):
        day, at = dt.date(2026, 11, 1), dt.time(1, 30)
        first, second = utc("2026-11-01T05:30"), utc(
            "2026-11-01T06:30"
        )  # 01:30 EDT, then 01:30 EST
        self.assertEqual(schedule.occurrence(day, at, TORONTO), first)
        self.assertTrue(schedule.due(at, TORONTO, utc("2026-10-31T05:30"), first))
        # Run at the first one: the second is no new occurrence.
        self.assertFalse(schedule.due(at, TORONTO, first, second))
        self.assertFalse(
            schedule.due(at, TORONTO, first, second + dt.timedelta(minutes=5))
        )
        self.assertEqual(
            schedule.next_due(at, TORONTO, first, second), utc("2026-11-02T06:30")
        )
        # The day after, 01:30 is EST.
        self.assertEqual(
            schedule.occurrence(dt.date(2026, 11, 2), at, TORONTO),
            utc("2026-11-02T06:30"),
        )

    def test_today_is_the_zones_day(self):
        """At 02:00 UTC on the 10th it is still the 9th in Toronto: a 21:00 run of the 9th that already happened is
        today's, and nothing is due until the 10th's."""
        at = dt.time(21, 0)
        ran = utc("2026-12-10T02:00")  # 21:00 EST on the 9th
        self.assertEqual(schedule.local_day(ran, TORONTO), dt.date(2026, 12, 9))
        self.assertFalse(schedule.due(at, TORONTO, ran, utc("2026-12-10T03:00")))
        self.assertTrue(schedule.due(at, TORONTO, ran, utc("2026-12-11T02:00")))

    def test_a_window_drops_a_run_missed_by_more(self):
        at = dt.time(3, 0)
        self.assertTrue(
            schedule.due(at, TORONTO, None, utc("2026-12-09T09:00"), window_h=2)
        )
        self.assertFalse(
            schedule.due(at, TORONTO, None, utc("2026-12-09T10:00"), window_h=2)
        )
        self.assertTrue(schedule.due(at, TORONTO, None, utc("2026-12-09T10:00")))
        self.assertEqual(
            schedule.next_due(at, TORONTO, None, utc("2026-12-09T10:00"), window_h=2),
            utc("2026-12-10T08:00"),
        )
        self.assertEqual(
            schedule.next_due(at, TORONTO, None, utc("2026-12-09T09:00"), window_h=2),
            utc("2026-12-09T08:00"),
        )


if __name__ == "__main__":
    unittest.main()
