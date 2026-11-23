#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Query release-0 SDPA graph applicability without running the vendored test bodies."""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import aotriton_layout as layout


_FIELDS = (
    "nodeid",
    "layout",
    "direction",
    "outcome",
    "engines",
    "reason",
    "reference_skip",
)
_NO_ENGINE = "No engine configurations available for the graph."


def _query(graph, handle, modes):
    try:
        status = graph.build_operation_graph(handle)
    except Exception as exc:
        return "graph-error", "", str(exc)
    if status.is_bad():
        return "graph-error", "", status.get_message()
    try:
        engines = sorted(
            {c.engine_name for c in graph.get_engine_configs(modes, handle)}
        )
    except RuntimeError as exc:
        reason = str(exc)
        return ("no-engine" if _NO_ENGINE in reason else "query-error"), "", reason
    return ("applicable" if engines else "no-engine"), ";".join(engines), ""


class _Inventory:
    def __init__(self, args, layouts, handle, modes, builders):
        self.args = args
        self.layouts = layouts
        self.handle = handle
        self.modes = modes
        self.builders = builders
        self.expected = None
        self.entries = Counter()
        self.outcomes = Counter()
        self.selected = 0
        self.collection_problem = None

    def _case(self, item, mode):
        name = Path(item.path).name
        try:
            rows = self.builders[name](item, mode)
            if not rows:
                raise ValueError("case returned no applicability rows")
            return rows
        except Exception as exc:
            return [("", None, "audit-error", f"{type(exc).__name__}: {exc}")]

    def pytest_collection_finish(self, session):
        items = session.items
        self.expected = len(items)
        if self.args.nodeids_file:
            wanted = set(self.args.nodeids_file.read_text().splitlines()) - {""}
            items = [item for item in items if item.nodeid in wanted]
            if len(items) != len(wanted):
                missing = wanted.difference(item.nodeid for item in items)
                self.collection_problem = (
                    f"{len(missing)} selected node IDs missing from collection"
                )
                return
        else:
            expected = json.loads(layout.LOCK.read_text())["collection"]["0"][
                self.args.suite
            ]
            if len(items) != expected:
                self.collection_problem = (
                    f"expected {expected} collected cases, got {len(items)}"
                )
                return
        index, count = self.args.shard
        if count > 1:
            items = sorted(items, key=lambda item: item.nodeid)[index - 1 :: count]
        self.selected = len(items)
        if not items:
            self.collection_problem = "no cases selected"
            return
        print(
            f"Auditing {len(items)} of {self.expected} cases in {', '.join(self.layouts)}",
            flush=True,
        )
        with self.args.out.open("x", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(_FIELDS)
            for i, item in enumerate(items, 1):
                for mode in self.layouts:
                    self.entries[mode] += 1
                    for direction, graph, outcome, reason in self._case(item, mode):
                        reference_skip = (
                            reason if outcome in ("ref_skip", "ref-skip") else ""
                        )
                        engines = ""
                        if graph is not None:
                            outcome, engines, reason = _query(
                                graph, self.handle, self.modes
                            )
                        elif not outcome or outcome in (
                            "applicable",
                            "ref_skip",
                            "ref-skip",
                        ):
                            outcome = "audit-error"
                            reason = reason or "case returned no graph and no reason"
                        writer.writerow(
                            (
                                item.nodeid,
                                mode,
                                direction,
                                outcome,
                                engines,
                                reason,
                                reference_skip,
                            )
                        )
                        self.outcomes[mode, direction, outcome] += 1
                if i % 10000 == 0:
                    output.flush()
                    print(f"Audited {i}/{len(items)} cases", flush=True)


def _shard(text):
    try:
        index, count = (int(value) for value in text.split("/"))
        if 1 <= index <= count:
            return index, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("shard must be I/N with 1 <= I <= N")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("forward", "default"), required=True)
    parser.add_argument(
        "--layout-mode", choices=("both", *layout.LAYOUT_MODES), default="both"
    )
    parser.add_argument("--hipdnn-prefix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    parser.add_argument(
        "--nodeids-file", type=Path, help="exact node IDs for a targeted check"
    )
    parser.add_argument("--shard", type=_shard, default=(1, 1))
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    for knob in (*layout.REFUSED_KNOBS, "PYTEST_ADDOPTS"):
        os.environ.pop(knob, None)
    os.environ["FOR_RELEASE"] = "0"
    os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    sys.path[:0] = [
        str(layout.SHIM),
        str(layout.SDPA_ROOT),
        str(layout.GPU_LEASE_PATH),
        str(layout.FLASH_TESTS),
    ]
    import hipdnn_frontend as hipdnn
    import pytest
    from hipdnn_aotriton_plugin import _bind_backend_first

    _bind_backend_first(args.hipdnn_prefix)
    import torch

    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    print(
        f"Device: {device.gcnArchName}; HIPDNN prefix: {args.hipdnn_prefix}", flush=True
    )
    torch.set_num_threads(1)
    handle = hipdnn.Handle()
    modes = [hipdnn.HeuristicMode.FALLBACK]
    layouts = (
        ("pytorch", "aotriton") if args.layout_mode == "both" else (args.layout_mode,)
    )
    if args.suite == "forward":
        from applicability_fwd import build_cases

        targets = ("test_forward.py",)
    else:
        from applicability_bwd import build_cases

        targets = ("test_backward.py", "test_varlen.py")
    builders = dict.fromkeys(targets, build_cases)
    audit = _Inventory(args, layouts, handle, modes, builders)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    status = pytest.main(
        [
            "--collect-only",
            "-p",
            "no:terminal",
            "-p",
            "no:cacheprovider",
            f"--rootdir={layout.SDPA_ROOT}",
            *(str(layout.FLASH_TESTS / name) for name in targets),
        ],
        plugins=[audit],
    )
    if status or audit.collection_problem:
        print(
            f"Collection failed ({status}): {audit.collection_problem or 'see pytest errors'}",
            file=sys.stderr,
        )
        return 2
    for (mode, direction, outcome), n in sorted(audit.outcomes.items()):
        print(mode, direction or "case", outcome, n)
    if any(audit.entries[mode] != audit.selected for mode in layouts):
        return 2
    return int(
        any(
            outcome in ("audit-error", "query-error")
            for _, _, outcome in audit.outcomes
        )
    )


if __name__ == "__main__":
    sys.exit(main())
