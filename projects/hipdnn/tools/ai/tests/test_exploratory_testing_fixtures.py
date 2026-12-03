# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Fixture builders for the hipdnn-exploratory-testing tests.

Other test files load this module by path:

    spec = importlib.util.spec_from_file_location("xt_fixtures", PATH)
    fx = importlib.util.module_from_spec(spec); spec.loader.exec_module(fx)

Everything here is synthetic: property ids, engine names and operations are invented.
"""

import importlib.util
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent / "skills" / "hipdnn-exploratory-testing"
SCRIPTS = SKILL / "scripts"

PROPERTY_IDS = ("widget-dtype", "widget-dims", "widget-layout")
# `miopen-provider` page: first header cell is `Property`, engines are the other headers.
PROPERTY_FIRST_ENGINES = ("Alpha Engine", "Beta Engine X2")
# `hip-kernel-provider` page: engines are the first-column cells of the body rows.
TRANSPOSED_ENGINES = ("Gamma kernel family", "Delta, fused")
OPS_BULLETS = {
    "miopen-provider": [
        "Widget operations (Forward, Backward)",
        "Gadget operations: training only",
    ],
    "hipblaslt-provider": ["Stand-alone Sprocket (FP32 inputs)"],
}


def load_xt(name):
    """Load `scripts/<name>.py` by path; `scripts/` is importable while it executes."""
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(
            f"xt_{name}", SCRIPTS / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


def write_hazard_dir(root):
    """Synthetic hazard directory: `property-checklist.md` and two provider pages."""
    root = Path(root)
    (root / "providers").mkdir(parents=True, exist_ok=True)
    heads = "\n\n".join(f"### {p}\n\n- Floor: 1.0.0." for p in PROPERTY_IDS)
    (root / "property-checklist.md").write_text(
        f"# Property checklist\n\n## Tensor properties\n\n{heads}\n", encoding="utf-8"
    )
    cols = " | ".join(PROPERTY_FIRST_ENGINES)
    rows = "\n".join(f"| `{p}` | C | CL |" for p in PROPERTY_IDS)
    (root / "providers" / "miopen-provider.md").write_text(
        "# Provider page\n\n## Condensed matrix\n\nC checked, CL loose.\n\n"
        f"| Property | {cols} |\n|---|---|---|\n{rows}\n\n## Candidates\n\n| Property | Note |\n|---|---|\n| x | y |\n",
        encoding="utf-8",
    )
    hdr = " | ".join(PROPERTY_IDS)
    body = "\n".join(f"| {e} | C | CL | I |" for e in TRANSPOSED_ENGINES)
    (root / "providers" / "hip-kernel-provider.md").write_text(
        f"# Provider page\n\n## Condensed matrix\n\n| Engine / family | {hdr} |\n|---|---|---|---|\n{body}\n",
        encoding="utf-8",
    )
    return root


def write_operation_support(path):
    """Synthetic `OperationSupport.md`: nested bullets under `### Available Plugins`."""
    out = ["# Operation support", "", "### Available Plugins", ""]
    for provider, bullets in OPS_BULLETS.items():
        out.append(
            f"- **[{provider} plugin](../../../dnn-providers/{provider}/docs/OperationSupport.md)** - text"
        )
        out.extend(f"  - {b}" for b in bullets)
        out.append("    - Nested sub-condition (should be excluded)")
        out.append("")
    out += ["### Other section", "", "  - not a plugin bullet"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def lane_brief_text(
    lane_id, kind="white-box", source="brief", provider=None, sections=2, risk=3
):
    """A lane brief in the report.md schema; `brief` lanes get `sections` checklist headings."""
    fm = [
        "---",
        f"id: {lane_id}",
        f"kind: {kind}",
        "area: synthetic area",
        "paths:",
        "  - projects/example/**",
        f"risk: {risk}",
        "start: [projects/example/README.md, projects/example/src/main.cpp]",
        f"checklist-source: {source}",
    ]
    if provider:
        fm.append(f"provider: {provider}")
    fm += ["---", "", f"# {lane_id}", ""]
    if source == "brief":
        fm += ["## Checklist", ""]
        for n in range(1, sections + 1):
            fm += [f"### {lane_id}.{n} Section {n}", "", "Text.", ""]
    return "\n".join(fm) + "\n"


def write_lane_brief(path, lane_id, **kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lane_brief_text(lane_id, **kw), encoding="utf-8")
    return path


STATE_HEADER = "lane\tkind\ttier\tscore\tquota_left\tfocus_open\topen\tclosed\tknown\tna\twaves\tlast_wave\tstate\tagent\tdeadline"


def state_text(rows, credit=None):
    """STATE.tsv text; each row is a tuple (lane, kind, state, agent, deadline, last_wave)."""
    out = [STATE_HEADER]
    for lane, kind, state, agent, deadline, last_wave in rows:
        out.append(
            f"{lane}\t{kind}\tmed\t10\t2\t1\t3\t1\t0\t0\t1\t{last_wave}\t{state}\t{agent or '-'}\t{deadline or '-'}"
        )
    for kind, value in (credit or {}).items():
        out.append(f"# credit {kind} {value}")
    return "\n".join(out) + "\n"


def make_run_dir(
    root,
    status,
    state_rows=None,
    runners=("alpha runner.sh --arch gfx942",),
    envelope=True,
    progress=(),
    queue_rows=(),
    grace="15 min",
):
    """A run directory under `root` with STATUS, PIN.md and, when given, STATE.tsv etc."""
    run = Path(root) / "runs" / "20260101-0123456789ab-1"
    cyc = max(int(status.split()[1]), 1)
    (run / f"c{cyc}" / "gate").mkdir(parents=True, exist_ok=True)
    (run / "STATUS").write_text(status + "\n", encoding="utf-8")
    pin = ["head: 0123456789abcdef", f"grace: {grace}"]
    pin += [f"runners: {r}" for r in runners]
    pin += [f"describe: {r.split()[0]} arch=gfx942 approval=per-cycle" for r in runners]
    (run / "PIN.md").write_text("\n".join(pin) + "\n", encoding="utf-8")
    if state_rows is not None:
        (run / "STATE.tsv").write_text(state_text(state_rows), encoding="utf-8")
    if envelope:
        rows = "\n".join(
            f"| {r.split()[0]} | 8 | 1h | 2 | 4 | 4 | 0 | 0 |" for r in runners
        )
        (run / f"c{cyc}" / "ENVELOPE.md").write_text(
            "| runner | approved | walltime | at_once | tester_share | orch_share | tester_used | orch_used |\n"
            f"|---|---|---|---|---|---|---|---|\n{rows}\n",
            encoding="utf-8",
        )
    if progress:
        lines = ["draft\trunner\tvariant\tstate\tjob\tupdated"]
        lines += [
            f"{d}\talpha\tdefault\t{s}\tj1\t2026-01-01T00:00:00Z" for d, s in progress
        ]
        (run / f"c{cyc}" / "gate" / "progress.tsv").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    if queue_rows:
        lines = [
            "| request | lane | test | arch | variant | runner | status | job |",
            "|---|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| r{i} | A1 | t | gfx942 | default | alpha | {s} | - |"
            for i, s in enumerate(queue_rows)
        ]
        (run / "DEVICE-QUEUE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def test_builders_write_expected_files(tmp_path):
    hz = write_hazard_dir(tmp_path / "hazard")
    assert (hz / "property-checklist.md").read_text().count("### ") == len(PROPERTY_IDS)
    assert {p.name for p in (hz / "providers").iterdir()} == {
        "miopen-provider.md",
        "hip-kernel-provider.md",
    }
    ops = write_operation_support(tmp_path / "docs" / "OperationSupport.md")
    assert "dnn-providers/miopen-provider/" in ops.read_text()


def test_make_run_dir_layout(tmp_path):
    run = make_run_dir(
        tmp_path,
        "cycle 1 testing wave 1",
        state_rows=[("A1", "black-box", "idle", "", "", 0)],
    )
    assert (run / "STATUS").read_text() == "cycle 1 testing wave 1\n"
    assert (run / "c1" / "ENVELOPE.md").exists() and (run / "STATE.tsv").exists()
