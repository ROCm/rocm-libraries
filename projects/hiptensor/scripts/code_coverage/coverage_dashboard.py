#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
#
# Renders a one-page HTML code coverage dashboard for hipTensor.
#
# Inputs:
#   --json      output of `llvm-cov export -summary-only ... --sources <hiptensor>/library`
#   --logs      directory holding one <test>.log per test executable run (optional). gtest
#               logs are counted per test case; other executables count as one case each.
#   --results   results.tsv of run_coverage.sh (optional): the verdict and exit code of each
#               process. It decides the result of an executable that is not a gtest, and a
#               failed process is listed whatever its log says.
#
# Usage:
#   python3 scripts/code_coverage/coverage_dashboard.py --json summary.json \
#       --source-root <hiptensor>/library --logs <logs_dir> --results results.tsv \
#       --build-dir <build_dir> --html-report <llvm-cov html dir> --out dashboard.html

import argparse
import datetime
import html
import json
import os
import re
import subprocess
from collections import defaultdict

GOOD, FAIR, LOW = 80.0, 60.0, 40.0
COLORS = {"good": "#16a34a", "fair": "#eab308", "low": "#f0883e", "poor": "#dc2626"}

GTEST_RUN = re.compile(r"^\[ RUN      \] (\S+)", re.MULTILINE)
# A result line names the case, then ", where GetParam() = ..." for a failed parameterized case,
# then the time. The summary gtest prints at the end repeats the failed and skipped cases.
GTEST_DONE = re.compile(r"^\[\s+(OK|FAILED|SKIPPED)\s+\] ([^\s,]+)", re.MULTILINE)
# Without results.tsv, the result of an executable that is not a gtest is read from its log.
NOT_RUNNABLE = re.compile(r"No such file or directory|command not found")
UNSUPPORTED = re.compile(r"unsupported host device", re.IGNORECASE)
ERROR = re.compile(
    r"terminate called|HIP runtime error|hipTensor error|Assertion .* failed|\bFAILED\b"
)
GTEST_RESULT = {"OK": "passed", "FAILED": "failed", "SKIPPED": "skipped"}
PROCESS_RESULT = {"PASS": "passed", "SKIP": "skipped"}


def grade(pct):
    if pct >= GOOD:
        return "good"
    if pct >= FAIR:
        return "fair"
    if pct >= LOW:
        return "low"
    return "poor"


def pct(covered, total):
    return 100.0 * covered / total if total else 0.0


def read_results(path):
    """Returns {test: (verdict, exit code)} from the results.tsv of run_coverage.sh."""
    results = {}
    if path:
        with open(path) as f:
            for line in f:
                fields = line.rstrip("\n").split("\t")
                if len(fields) >= 3:
                    results[fields[0]] = (fields[1], fields[2])
    return results


def count_tests(log_dir, results):
    """Returns per-case counts and the failed processes, as (test, exit code).

    A gtest case that starts but never reports a result crashed. An executable that ran no
    gtest case counts as one case, with the verdict of its process.
    """
    stats = defaultdict(int)
    if not log_dir or not os.path.isdir(log_dir):
        return None, []
    for name in sorted(os.listdir(log_dir)):
        if not name.endswith(".log"):
            continue
        with open(os.path.join(log_dir, name), errors="replace") as f:
            text = f.read()
        verdict = results.get(name[: -len(".log")], (None, None))[0]
        started = GTEST_RUN.findall(text)
        if started:
            done = {case: result for result, case in GTEST_DONE.findall(text)}
            for case in dict.fromkeys(started):
                stats[GTEST_RESULT.get(done.get(case), "crashed")] += 1
        elif verdict:
            stats[PROCESS_RESULT.get(verdict, "failed")] += 1
        elif NOT_RUNNABLE.search(text):
            stats["failed"] += 1
        elif UNSUPPORTED.search(text):
            stats["skipped"] += 1
        elif ERROR.search(text):
            stats["failed"] += 1
        else:
            stats["passed"] += 1
    stats["cases"] = sum(stats[k] for k in ("passed", "failed", "crashed", "skipped"))
    failed_processes = [
        (test, code) for test, (verdict, code) in results.items() if verdict == "FAIL"
    ]
    return stats, failed_processes


def git_info(path):
    def run(*args):
        try:
            return subprocess.run(
                ["git", "-C", path, *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return (
        run("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        run("rev-parse", "--short=11", "HEAD") or "unknown",
    )


def gpu_targets(build_dir):
    cache = os.path.join(build_dir or "", "CMakeCache.txt")
    if os.path.isfile(cache):
        with open(cache) as f:
            for line in f:
                if line.startswith(("GPU_TARGETS:", "AMDGPU_TARGETS:")):
                    return line.split("=", 1)[1].strip()
    return "unknown"


def bar(percent, cls, width="100%"):
    return (
        f'<div class="bar" style="width:{width}"><div class="fill" '
        f'style="width:{percent:.1f}%;background:{COLORS[cls]}"></div></div>'
    )


def file_link(abs_path, rel_path, html_report, out_dir):
    label = split_path(rel_path)
    if html_report:
        target = os.path.join(html_report, "coverage", abs_path.lstrip("/") + ".html")
        if os.path.isfile(target):
            return (
                f'<a href="{html.escape(os.path.relpath(target, out_dir))}">{label}</a>'
            )
    return label


def split_path(rel_path):
    head, _, tail = rel_path.rpartition("/")
    return f'<span class="dim">{html.escape(head + "/" if head else "")}</span>{html.escape(tail)}'


def render(args):
    with open(args.json) as f:
        data = json.load(f)["data"][0]
    totals = data["totals"]
    root = os.path.abspath(args.source_root).rstrip("/") + "/"
    out_dir = os.path.dirname(os.path.abspath(args.out))

    files = []
    for entry in data["files"]:
        name = entry["filename"]
        rel = name[len(root) :] if name.startswith(root) else name
        lines = entry["summary"]["lines"]
        files.append((name, rel, lines["covered"], lines["count"]))

    dirs = defaultdict(lambda: [0, 0, 0])
    for _, rel, covered, count in files:
        d = dirs[os.path.dirname(rel) + "/"]
        d[0] += covered
        d[1] += count
        d[2] += 1
    dir_rows = sorted(
        ((k, *v) for k, v in dirs.items() if v[1]),
        key=lambda r: (-pct(r[1], r[2]), r[0]),
    )
    least = sorted(
        (f for f in files if f[3] >= args.min_lines),
        key=lambda f: (pct(f[2], f[3]), -f[3]),
    )[: args.top]

    branch, commit = git_info(args.source_root)
    subtitle = " · ".join(
        s
        for s in (
            f"{args.suite} on {gpu_targets(args.build_dir)}",
            f"{branch} @ {commit}",
            args.date or datetime.date.today().isoformat(),
            args.note,
        )
        if s
    )

    line_total = totals["lines"]
    line_pct = pct(line_total["covered"], line_total["count"])
    line_cls = grade(line_pct)

    results = read_results(args.results)
    stats, failed_processes = count_tests(args.logs, results)
    chips = ""
    if stats:
        chips = "".join(
            f'<span class="chip">{label} <b>{stats[key]:,}</b></span>'
            for label, key in (
                ("Cases", "cases"),
                ("Passed", "passed"),
                ("Failed", "failed"),
                ("Crashed", "crashed"),
                ("Skipped", "skipped"),
            )
        )
    # A process can fail though every case it ran passed, for example when it crashes at exit.
    failures = ""
    if results:
        cls = "chip bad" if failed_processes else "chip"
        chips += (
            f'<span class="{cls}">Failed processes <b>{len(failed_processes):,}</b>'
            f" of {len(results):,}</span>"
        )
    if failed_processes:
        failures = '<div class="failures">Failed processes: ' + ", ".join(
            f"{html.escape(test)} (exit code {html.escape(code)})"
            for test, code in failed_processes
        )
        failures += "</div>"

    legend = "".join(
        f'<span><i style="background:{COLORS[c]}"></i>{t}</span>'
        for c, t in (
            ("good", f"Good &ge; {GOOD:.0f}%"),
            ("fair", f"Fair {FAIR:.0f}&ndash;{GOOD:.0f}%"),
            ("low", f"Low {LOW:.0f}&ndash;{FAIR:.0f}%"),
            ("poor", f"Poor &lt; {LOW:.0f}%"),
        )
    )

    cards = ""
    for label, key in (
        ("Functions", "functions"),
        ("Branches", "branches"),
        ("Regions", "regions"),
    ):
        m = totals[key]
        p = pct(m["covered"], m["count"])
        cards += (
            f'<div class="card small"><div class="lbl"><i style="background:{COLORS[grade(p)]}"></i>'
            f'{label}</div><div class="num">{p:.1f}%</div>'
            f'<div class="dim">{m["covered"]:,} / {m["count"]:,}</div></div>'
        )

    dir_html = "".join(
        f'<tr><td class="mono">{html.escape(d)}</td><td>{bar(pct(c, n), grade(pct(c, n)))}</td>'
        f'<td class="pct">{pct(c, n):.1f}%</td><td class="dim">{c:,} / {n:,}</td>'
        f'<td class="dim">{k} file{"s" if k != 1 else ""}</td></tr>'
        for d, c, n, k in dir_rows
    )

    least_html = "".join(
        f'<tr><td class="mono">{file_link(a, r, args.html_report, out_dir)}</td>'
        f"<td>{bar(pct(c, n), grade(pct(c, n)))}</td>"
        f'<td class="pct">{pct(c, n):.1f}%</td><td class="dim">{c:,} / {n:,}</td></tr>'
        for a, r, c, n in least
    )

    detail = ""
    if args.html_report and os.path.isfile(
        os.path.join(args.html_report, "index.html")
    ):
        detail = (
            f' &middot; <a href="{html.escape(os.path.relpath(os.path.join(args.html_report, "index.html"), out_dir))}">'
            "line-by-line report</a>"
        )

    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html.escape(args.title)}</title>
<style>
body{{margin:0;background:#0b0e14;color:#e6edf3;font:14px/1.4 -apple-system,"Segoe UI",Inter,Helvetica,Arial,sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:28px 32px}}
h1{{font-size:24px;margin:0 0 4px;font-weight:700}}
.sub{{color:#8b949e;font-size:13px;margin-bottom:12px}}
.row{{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}}
.chip{{display:inline-block;border:1px solid #30363d;border-radius:6px;padding:3px 9px;margin-right:6px;font-size:12px;color:#c9d1d9}}
.chip.bad{{border-color:#dc2626;color:#fca5a5}}
.failures{{color:#fca5a5;font-size:12px;margin-top:8px}}
.legend span{{margin-left:14px;font-size:12px;color:#c9d1d9}}
i{{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;vertical-align:0}}
.panel{{background:#11151c;border:1px solid #262c36;border-radius:8px;padding:20px 22px;margin-top:16px}}
.big{{font-size:52px;font-weight:600;letter-spacing:-1px}}
.badge{{font-size:11px;font-weight:700;padding:2px 7px;border-radius:4px;margin-left:12px;vertical-align:14px;color:#0b0e14}}
.lbl{{font-weight:600;font-size:13px}}
.dim,.dim a{{color:#8b949e}}
.card.small{{border:1px solid #262c36;border-radius:8px;padding:12px 14px;min-width:120px}}
.card .num{{font-size:26px;font-weight:600;margin:4px 0 2px}}
.bar{{height:6px;background:#262c36;border-radius:3px;overflow:hidden}}
.bar .fill{{height:100%;border-radius:3px}}
.bar.total{{height:14px;margin-top:14px}}
.ticks{{display:flex;justify-content:space-between;color:#8b949e;font-size:11px;margin-top:6px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
td{{padding:6px 6px;white-space:nowrap}}
td:nth-child(2){{width:28%}}
.mono{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px}}
.mono a{{color:#e6edf3;text-decoration:none}}.mono a:hover{{text-decoration:underline}}
.pct{{font-weight:700;text-align:right}}
h2{{font-size:14px;margin:0 0 10px}}h2 small{{color:#8b949e;font-weight:400;margin-left:6px}}
.foot{{color:#8b949e;font-size:11.5px;margin-top:16px}}
a{{color:#58a6ff}}
@media (max-width:900px){{.cols{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap">
<h1>{html.escape(args.title)}</h1>
<div class="sub">{html.escape(subtitle)}</div>
<div class="row"><div>{chips}</div><div class="legend">{legend}</div></div>
{failures}

<div class="panel row" style="align-items:stretch">
  <div style="flex:1;min-width:420px">
    <div class="lbl">Total line coverage</div>
    <div><span class="big">{line_pct:.1f}%</span><span class="badge" style="background:{COLORS[line_cls]}">{line_cls.upper()}</span>
    <span class="dim" style="margin-left:12px">{line_total["covered"]:,} of {line_total["count"]:,} lines covered &middot; {line_total["count"] - line_total["covered"]:,} missed</span></div>
    <div class="bar total"><div class="fill" style="width:{line_pct:.1f}%;background:{COLORS[line_cls]}"></div></div>
    <div class="ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
  </div>
  <div class="row" style="gap:12px;align-items:stretch">{cards}</div>
</div>

<div class="cols">
  <div class="panel"><h2>Line coverage by directory<small>covered / total lines</small></h2><table>{dir_html}</table></div>
  <div class="panel"><h2>Least-covered files<small>files with at least {args.min_lines} lines &middot; covered / total lines</small></h2><table>{least_html}</table></div>
</div>
<div class="foot">{html.escape(args.footer)}{detail}</div>
</div></body></html>
"""
    with open(args.out, "w") as f:
        f.write(page)
    print(f"wrote {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", required=True, help="llvm-cov export -summary-only output")
    p.add_argument(
        "--source-root",
        required=True,
        help="path stripped from file names (hiptensor/library)",
    )
    p.add_argument("--out", required=True, help="output HTML file")
    p.add_argument("--logs", help="directory of per-test .log files")
    p.add_argument("--results", help="results.tsv of run_coverage.sh: process verdicts")
    p.add_argument(
        "--build-dir", help="build tree, used to read GPU_TARGETS from CMakeCache.txt"
    )
    p.add_argument(
        "--html-report", help="llvm-cov show -format=html output directory, for links"
    )
    p.add_argument("--title", default="hipTensor code coverage")
    p.add_argument("--suite", default="rtest codecoverage set")
    p.add_argument(
        "--note", default="HIPTENSOR_ENABLE_COVERAGE=ON, one process per test"
    )
    p.add_argument("--date", help="report date (default: today)")
    p.add_argument(
        "--min-lines",
        type=int,
        default=100,
        help="minimum lines for least-covered list",
    )
    p.add_argument("--top", type=int, default=12, help="number of least-covered files")
    p.add_argument(
        "--footer",
        default="LLVM source-based coverage of libhiptensor.so and the test executables, sources "
        "restricted to library/.",
    )
    args = p.parse_args()
    render(args)


if __name__ == "__main__":
    main()
