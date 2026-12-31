#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Where each stage of a megakernel launch spends its time, from a raw stage trace.

  megakernel_stage_latency.py trace.json [--rank N | --rank all] [--json]

The trace is what example 67 writes with `-trace=N -trace_dump=trace.json`: for every rank and
workgroup the words of ck_tile::Megakernel's stage trace (megakernel.hpp): the clock at entry,
then per stage the clock when the workgroup left it, the ticks it waited on dependencies and the
items it ran; with Policy::kTraceItems (example 67: -DL67_TRACE_ITEMS=1) also the clock when its
first item left the wait, when that item returned and when its last item returned.

A workgroup that has work in a stage is a worker of that stage. Per stage, in microseconds:

  items     work items of the stage, and how many workgroups ran them
  starts    when the first worker began its first item, counted from the launch's first entry
  ends      when the last worker left the stage: the stage is over for everyone after this
  gap       starts minus the end of the stage this one most likely waited for (the latest earlier
            stage that was over by then): the hand-over. Nothing computes during it.
  span      ends minus starts
  item      a worker's time per item (median over workers), wait excluded
  pass      what the stage costs a workgroup that has no item in it (median)
With item marks:
  first     the first item of a worker (median)
  next      each later item of a worker (median over workers with more than one item)
  signal    from a worker's last item to its leaving the stage (median): publishing the results

"gap" and "span" of the stages on the critical path add up to the launch. A stage whose gap is
large is waiting to be told; one whose span is far above its item time is short of workgroups or
waits inside its items (an exchange polls its peers there); one whose first item is far above the
next ones pays to get started (cold code, cold data).

Without item marks the start of a worker is its arrival plus its wait, which is exact when it
waited once (one item, or later items that found their dependency met)."""
import argparse
import json
import statistics as st
import sys


def load(path):
    d = json.load(open(path))
    if d.get("format") != 1:
        sys.exit(f"{path}: not a stage trace (format {d.get('format')})")
    return d


def rank_table(d, words):
    """Per-stage figures of one rank; `words` is its grid * d['words'] trace words."""
    nst, per, tick = len(d["stages"]), d["words"], d["tick_us"]
    grid = len(words) // per
    marks = bool(d.get("item_marks"))
    wg = [words[b * per : (b + 1) * per] for b in range(grid)]
    t0 = min(w[0] for w in wg)
    us = lambda ticks: (ticks - t0) * tick
    rows, over = [], []  # over: (stage index, end) of the stages seen so far
    for s in range(nst):
        workers = []
        idle = []
        for w in wg:
            arrive = us(w[0] if s == 0 else w[1 + 3 * (s - 1)])
            end = us(w[1 + 3 * s])
            waited = w[2 + 3 * s] * tick
            n = w[3 + 3 * s]
            if n == 0:
                idle.append(end - arrive)
                continue
            x = dict(arrive=arrive, end=end, n=n, wait=waited)
            if marks:
                m = w[1 + 3 * nst + 3 * s : 4 + 3 * nst + 3 * s]
                x.update(
                    start=us(m[0]),
                    first=(m[1] - m[0]) * tick,
                    next=(m[2] - m[1]) * tick / (n - 1) if n > 1 else None,
                    signal=end - us(m[2]),
                    busy=us(m[2]) - us(m[0]),
                )
            else:
                x.update(start=arrive + waited, busy=end - arrive - waited)
            workers.append(x)
        row = dict(
            stage=d["stages"][s],
            items=sum(x["n"] for x in workers),
            workers=len(workers),
            passthrough=st.median(idle) if idle else None,
        )
        if workers:
            starts, ends = min(x["start"] for x in workers), max(
                x["end"] for x in workers
            )
            # The stage this one waited for: the latest earlier stage that was over when the first
            # worker started (half a microsecond of slack for the clock).
            before = [(e, i) for i, e in over if e <= starts + 0.5]
            dep_end, dep = max(before) if before else (0.0, None)
            row.update(
                starts=starts,
                ends=ends,
                span=ends - starts,
                gap=starts - dep_end,
                after=d["stages"][dep] if dep is not None else "launch",
                item=st.median(x["busy"] / x["n"] for x in workers),
                wait=st.median(x["wait"] for x in workers),
            )
            if marks:
                nx = [x["next"] for x in workers if x["next"] is not None]
                row.update(
                    first=st.median(x["first"] for x in workers),
                    next=st.median(nx) if nx else None,
                    signal=st.median(x["signal"] for x in workers),
                )
            over.append((s, ends))
        rows.append(row)
    return rows, max(us(w[1 + 3 * (nst - 1)]) for w in wg), marks


def critical_path(rows):
    """Stages from the last one back along `after`: their gap and span add up to the launch."""
    by_name = {r["stage"]: r for r in rows if r["workers"]}
    path, cur = [], next((r for r in reversed(rows) if r["workers"]), None)
    while cur is not None:
        path.append(cur)
        cur = by_name.get(cur["after"])
    return path[::-1]


def fmt(v, w=7):
    return f"{v:{w}.1f}" if v is not None else " " * (w - 1) + "-"


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("trace")
    p.add_argument("--rank", default="0", help="a rank number, or 'all' (default 0)")
    p.add_argument("--json", action="store_true", help="print the figures as JSON")
    a = p.parse_args()
    d = load(a.trace)
    ranks = range(len(d["ranks"])) if a.rank == "all" else [int(a.rank)]
    out = {}
    for r in ranks:
        rows, total, marks = rank_table(d, d["ranks"][r])
        out[r] = dict(
            total=total, stages=rows, critical=[x["stage"] for x in critical_path(rows)]
        )
        if a.json:
            continue
        print(
            f"rank {r} of {d['world']}: grid {d['grid']}, launch {total:.1f} us"
            f"{', item marks' if marks else ''}"
        )
        head = f"  {'stage':14s} {'items':>6s} {'wgs':>4s} {'starts':>7s} {'ends':>7s} {'gap':>7s} {'span':>7s} {'item':>7s} {'pass':>7s}"
        if marks:
            head += f" {'first':>7s} {'next':>7s} {'signal':>7s}"
        print(head + "  waited for")
        for x in rows:
            if not x["workers"]:
                continue
            line = (
                f"  {x['stage']:14s} {x['items']:6d} {x['workers']:4d} {fmt(x['starts'])} {fmt(x['ends'])} "
                f"{fmt(x['gap'])} {fmt(x['span'])} {fmt(x['item'])} {fmt(x['passthrough'])}"
            )
            if marks:
                line += f" {fmt(x['first'])} {fmt(x['next'])} {fmt(x['signal'])}"
            print(line + f"  {x['after']}")
        path = critical_path(rows)
        gaps, spans = sum(x["gap"] for x in path), sum(x["span"] for x in path)
        print(f"  critical path: {' > '.join(x['stage'] for x in path)}")
        print(
            f"  on it: hand-over gaps {gaps:.1f} us, stage spans {spans:.1f} us, together {gaps + spans:.1f} us"
        )
    if a.json:
        json.dump(out, sys.stdout, indent=1)
        print()


if __name__ == "__main__":
    main()
