# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Stand-ins for ``coverage``'s probes that a spawned probe process can import. No generator.

Each verdict depends on (arch, label, layout) and on the preflight's scorer answer alone, as a
real probe's does. ``DISCOVERY_STUB_LOG`` names a file every call appends to when it starts
(pid, label, layout, guard rules) and when it ends, which is how a test sees where, in what
order and how many at once the probes ran.
"""

import json
import os
import subprocess  # nosec B404 - starts one sleep, to be stopped with the probe
import time

from kintsugi.advisor.zeroshot import coverage, discovery, guard

LOG = "DISCOVERY_STUB_LOG"
OPEN = "DISCOVERY_STUB_OPEN"  # a file each probe opens, where a denied one is a guard violation
OPEN_FOR = "DISCOVERY_STUB_OPEN_FOR"  # only this label, or "label layout", opens it
WORKERS = "DISCOVERY_STUB_WORKERS"  # a file each probe process adds its pid to as it starts
# A label's behaviour is its first word; NN probes of earlier labels take longer, so probes
# finish out of table order.
NAMES = (
    "slow-served",
    "excluded",
    "served",
    "mixed",
    "gap",
    "inconclusive",
    "error",
    "served-2",
    "served-3",
)
# For a test's own candidate table. ``lingers`` is served, and its variants never end.
FAILING = ("raises", "dies", "sleeps", "sleeps-2", "spawns", "lingers", "lingers-2")
KEYS = {name: {"key": [name.split("-")[0].upper()] * 4} for name in NAMES + FAILING}
# For a test's own candidate table. A type with a 4- or 6-bit input, served in NN and a gap in
# every other layout, where ``same_kernel`` would hand out NN's verdict.
NARROW = "narrow"
KEYS[NARROW] = {"key": [next(iter(coverage.FAMILY_CAPS))] * 2 + ["NARROW"] * 2}
# For a test's own candidate table. A gap in NN, served in every other layout.
LATE = "late"
KEYS[LATE] = {"key": ["LATE"] * 4}
LABELS = {name: KEYS[name] for name in NAMES}
LAYOUTS = ("NN", "NT", "TN", "TT")
NN_SECONDS = {"slow-served": 0.6, "served": 0.2, "mixed": 0.1}


def candidates():
    return LABELS


def began(*_):
    """A probe process's setup, which notes the process in the ``WORKERS`` file before any probe."""
    if os.environ.get(WORKERS):
        with open(os.environ[WORKERS], "a") as handle:
            handle.write(f"{os.getpid()}\n")


_ADOPT = discovery.adopt_preflight  # the real one, whatever a test puts in its place


def adopted(arch, scorer):
    """``discovery.adopt_preflight`` that also notes the process (``began``). A test sets it
    in its place to see every process the matrix pool starts."""
    began()
    _ADOPT(arch, scorer)


def layouts(label):
    return LAYOUTS


def _log(label, layout, **facts):
    active = guard.active()
    only = os.environ.get(OPEN_FOR)
    if os.environ.get(OPEN) and "ended" not in facts and only in (None, label, f"{label} {layout}"):
        try:
            with open(os.environ[OPEN]):
                pass
        except OSError:  # a real probe turns its own failures into a verdict, as here
            pass
    if os.environ.get(LOG):
        entry = {
            "pid": os.getpid(),
            "label": label,
            "layout": layout,
            "at": time.monotonic(),
            "guarded": active is not None,
            "denied": active.denied if active else None,
            "allowed": active.allowed if active else None,
            **facts,
        }
        with open(os.environ[LOG], "a") as handle:
            handle.write(json.dumps(entry) + "\n")


def probe(arch, label, layout="NN"):
    """A verdict shaped like ``coverage.probe``'s, refusal tuples included."""
    _log(label, layout)
    try:
        return _verdict(arch, label, layout)
    finally:
        _log(label, layout, ended=True)


def _verdict(arch, label, layout):
    if layout == "NN":
        time.sleep(NN_SECONDS.get(label, 0.0))
    kind = label.split("-")[0]
    verdict = {"type": label, "layout": layout, "key": KEYS[label]["key"]}

    def out(status, reason, **extra):
        return dict(verdict, status=status, served=status == "served", reason=reason, **extra)

    if kind == "excluded":
        refusals = {"[16, 16, 4, 1]": ("isa", "invalid instruction"), "MAC": ("tensilelite", "no")}
        return out("excluded", "a capability rule", refusals=refusals, layout_independent=True)
    if kind == "error":
        return out("error", "toolchain: the assembler could not run")
    if kind == "inconclusive":
        return out("inconclusive", f"no kernel assembled in {layout}", refusals={"MAC": ("?", "?")})
    if kind == "raises":
        raise ValueError(f"no verdict for {label} {layout}")
    if kind == "dies":
        os._exit(3)
    if kind == "sleeps":
        time.sleep(600)
    if kind == "spawns":  # a tool a probe runs, as a real one runs the assembler
        child = subprocess.Popen(["sleep", "600"])  # nosec B603 B607
        _log(label, layout, child=child.pid)
        time.sleep(600)
    scorer = coverage._SCORER.get(arch) or {"available": True}
    if kind == "gap" or not scorer["available"]:
        return out("gap", f"legal on {arch}, unscored: {scorer.get('detail')}")
    if kind == LATE and layout == "NN":  # the gap names the instruction that did not assemble
        seeding = {"family": "mi", "matrix_instruction": [32, 32, 4, 1]}
        return out("gap", f"legal on {arch}, not synthesized in NN", kernel_family=seeding)
    return out(
        "served" if layout == "NN" or kind not in ("mixed", NARROW) else "gap",
        "" if layout == "NN" else f"probed in {layout}",
        ranked_by_origami=True,
        kernel_family={"family": "mi", "matrix_instruction": [16, 16, 4, 1]},
    )


def same_kernel(arch, label, layout, nn):
    """NN's verdict for ``layout``, as ``coverage._same_kernel`` gives it; None (a full probe
    follows) for a type that is not served, a ``mixed`` type and every TT layout."""
    _log(label, f"{layout}:same-kernel")
    if nn["status"] != "served" or label.startswith("mixed") or layout == "TT":
        return None
    return dict(nn, layout=layout, reason=nn["reason"] or f"NN's kernel assembles in {layout}")


def variants(arch, rows, workers=1, progress=None):
    """Two form rows per served type, one process per type when there are several."""
    if workers and workers > 1 and len(rows) > 1:

        def tick(done, total):
            if progress:
                progress(f"probed the variants of {done} of {total} types on {arch}")

        calls = [(arch, [row]) for row in rows]
        chunks = discovery.each(workers, variants, calls, setup=began, tick=tick)
        return [entry for chunk in chunks for entry in chunk]
    found = []
    for row in rows:
        _log(row["type"], "variants")
        time.sleep(600 if row["type"].startswith("lingers") else NN_SECONDS.get(row["type"], 0.0))
        if row["served"]:
            found += [
                {
                    "type": row["type"],
                    "variant": name,
                    "class": "scale",
                    "layouts": {"NN": status},
                    "reasons": {"NN": "a stub"},
                    "status": status,
                }
                for name, status in (("UseScaleCD", "scoped"), ("UseScaleAB=Vector", "refused"))
            ]
    return found


def square(value, seconds=0.0):
    time.sleep(seconds)
    return value * value


def meet(directory, count, patience=60.0):
    """This process's pid, returned once ``count`` processes are in this call together."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, str(os.getpid())), "w"):
        pass
    deadline = time.monotonic() + patience
    while len(os.listdir(directory)) < count and time.monotonic() < deadline:
        time.sleep(0.01)
    return os.getpid()
