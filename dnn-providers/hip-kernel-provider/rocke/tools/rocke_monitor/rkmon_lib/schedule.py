# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Times of day in the monitor's time zone: the one home of when a daily schedule falls due.

A schedule names a wall-clock time, "HH:MM", in the monitor's time zone (`zone`): the deploy setting
monitor.time_zone, an IANA name such as EXAMPLE ("Europe/Berlin"); blank, UTC. "localtime" is refused: it names
the zone of the machine that reads it (in the container, the container's), not one zone. Its daylight saving time is followed:
- a time that does not exist on a day (the clocks jump over it) falls at the first minute after the jump;
- a time that happens twice on a day (the clocks go back) falls once, at its first occurrence.
"Today" is the day in that zone.

- `zone(cfg)`: the zone (a tzinfo). A name that is no known zone is a configuration problem (`zone_problem`), and
  reads as UTC here, so a schedule still runs. `zone_name(cfg)`: its name, as `rkmon check` shows it.
- `host_zone_name()`: the IANA name of this machine's own zone ("" when it has none), which setup suggests.
- `zone_problem(name)` and `at_problem(text)`: what is wrong with a zone name or an "HH:MM" text, "" when nothing is;
  `zone_why(name)`: the zone's problem in a few words. rk doctor checks that this machine knows EXAMPLE (its time zone
  data, which the image carries).
- `parse_at(text)`: "HH:MM" as a datetime.time; ValueError for anything else.
- `occurrence(day, at, tz)`: the UTC moment AT falls on the local date DAY.
- `local_day(when, tz)`: the local date of the UTC moment WHEN.
- `latest(at, tz, when)`: the last occurrence at or before WHEN; `following(at, tz, when)`: the first one after it.
- `due(at, tz, last, when, window_h=None)`: whether a schedule that last ran at LAST (UTC; None: never) is due at
  WHEN: an occurrence at or before WHEN that LAST is before, and with WINDOW_H, WHEN less than WINDOW_H hours after
  that occurrence (a run missed by more waits for the next day's).
- `next_due(at, tz, last, when, window_h=None)`: the moment `due` next holds: the latest occurrence while it is due
  now, else the next occurrence after WHEN.
- DAILY: each daily schedule's name and the package key of its time; `at_of(cfg, name)`: its time (the key's default
  when the configuration's is no time of day, a configuration problem); `shown(when, tz)`: a moment as the zone's
  wall clock, as `rkmon check` shows the next run.

Every moment is an aware UTC datetime. Standard library only.
"""

from __future__ import annotations

import datetime as dt
import os
import pathlib
import re
import zoneinfo

from . import registry

KEY = "time_zone"  # the configuration key monitor.time_zone feeds
EXAMPLE = "Europe/Berlin"  # the zone the texts give as an example
AT = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
LOCALTIME = pathlib.Path("/etc/localtime")
UTC = dt.timezone.utc
# The names of zones that are UTC all year: a host in one of them needs no zone of its own.
UTC_NAMES = (
    "UTC",
    "Etc/UTC",
    "UCT",
    "Etc/UCT",
    "Universal",
    "Etc/Universal",
    "Zulu",
    "Etc/Zulu",
    "GMT",
    "Etc/GMT",
)
DAILY = {"clone upkeep": "upkeep.time"}  # rkmon_lib/upkeep.py


def zone_why(name: str) -> str:
    """What is wrong with the zone NAME, in a few words ("" for blank or a known IANA zone)."""
    name = str(name or "").strip()
    if not name:
        return ""
    if name.lower() == "localtime":
        return "the zone of the machine that reads it (in the container, the container's), not one zone"
    try:
        zoneinfo.ZoneInfo(name)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError, OSError):
        return "no time zone this machine knows"
    return ""


def zone_problem(name: str) -> str:
    """What is wrong with the zone NAME ("" for blank or a known IANA zone)."""
    why = zone_why(name)
    return (
        f'{str(name).strip()!r} is {why}; use an IANA name such as "{EXAMPLE}"'
        if why
        else ""
    )


def at_problem(text) -> str:
    """What is wrong with the time of day TEXT ("" for "HH:MM", 00:00 to 23:59)."""
    return (
        ""
        if AT.match(str(text or ""))
        else f"{text!r} is no time of day; use HH:MM, 00:00 to 23:59"
    )


def parse_at(text: str) -> dt.time:
    m = AT.match(str(text or ""))
    if not m:
        raise ValueError(at_problem(text))
    return dt.time(int(m.group(1)), int(m.group(2)))


def host_zone_name() -> str:
    """The IANA name of this machine's zone: TZ when it names one, else what /etc/localtime links to; "" when
    neither does."""
    name = os.environ.get("TZ", "").lstrip(":").strip()
    if name and not zone_problem(name):
        return name
    target = os.path.realpath(LOCALTIME)
    if "/zoneinfo/" in target:
        name = target.split("/zoneinfo/", 1)[1]
        if not zone_problem(name):
            return name
    return ""


def zone_name(cfg: dict) -> str:
    name = str(registry.value(cfg, KEY, registry.BLANK) or "").strip()
    return name if name and not zone_problem(name) else "UTC"


def zone(cfg: dict) -> dt.tzinfo:
    name = zone_name(cfg)
    return UTC if name == "UTC" else zoneinfo.ZoneInfo(name)


def _exists(wall: dt.datetime, tz: dt.tzinfo) -> bool:
    """Whether the naive local time WALL happens in TZ (a round trip through UTC gives it back)."""
    there = wall.replace(tzinfo=tz, fold=0)
    return there.astimezone(UTC).astimezone(tz).replace(tzinfo=None) == wall


def occurrence(day: dt.date, at: dt.time, tz: dt.tzinfo) -> dt.datetime:
    wall = dt.datetime.combine(day, at)
    for _ in range(24 * 60):  # a jump is never a day long
        if _exists(wall, tz):
            return wall.replace(tzinfo=tz, fold=0).astimezone(UTC)
        wall = wall.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    raise ValueError(f"no time of {day} exists in {tz}")


def local_day(when: dt.datetime, tz: dt.tzinfo) -> dt.date:
    return when.astimezone(tz).date()


def latest(at: dt.time, tz: dt.tzinfo, when: dt.datetime) -> dt.datetime:
    day = local_day(when, tz)
    for back in range(3):
        t = occurrence(day - dt.timedelta(days=back), at, tz)
        if t <= when:
            return t
    raise ValueError(
        f"no occurrence of {at} before {when}"
    )  # pragma: no cover - a day always has one


def following(at: dt.time, tz: dt.tzinfo, when: dt.datetime) -> dt.datetime:
    day = local_day(when, tz)
    for ahead in range(3):
        t = occurrence(day + dt.timedelta(days=ahead), at, tz)
        if t > when:
            return t
    raise ValueError(
        f"no occurrence of {at} after {when}"
    )  # pragma: no cover - a day always has one


def due(
    at: dt.time,
    tz: dt.tzinfo,
    last: dt.datetime | None,
    when: dt.datetime,
    window_h: float | None = None,
) -> bool:
    t = latest(at, tz, when)
    if last is not None and last >= t:
        return False
    return window_h is None or when < t + dt.timedelta(hours=window_h)


def next_due(
    at: dt.time,
    tz: dt.tzinfo,
    last: dt.datetime | None,
    when: dt.datetime,
    window_h: float | None = None,
) -> dt.datetime:
    if due(at, tz, last, when, window_h):
        return latest(at, tz, when)
    return following(at, tz, when)


def at_of(cfg: dict, name: str) -> dt.time:
    key = DAILY[name]
    text = registry.value(cfg, key, registry.BLANK)
    return parse_at(text if not at_problem(text) else registry.default(key))


def shown(when: dt.datetime, tz: dt.tzinfo) -> str:
    return when.astimezone(tz).strftime("%Y-%m-%d %H:%M %Z")
