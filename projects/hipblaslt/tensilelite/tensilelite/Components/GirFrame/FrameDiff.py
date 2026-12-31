# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare the two halves of the GIR frame differential for a kernel the recorder describes.

TensileLite states the frame it derived from the swaps the recorder marked (`LegacyDump`) and
StinkyTofu states what it derived from the contract (`GirFrameDumpPass`). The checks:

- S, structure: one anchor per physical block, and every physical anchor-to-anchor transition is
  a GIR edge -- including a second physical copy of a GIR block entered without a back edge.
- A, action coverage: StinkyTofu realizes exactly the actions TensileLite stamped, and the
  converter saw every stamped instruction.
- F, frames: StinkyTofu imported the contract TensileLite built, and every anchored block runs
  under the same frames on both sides.
- Z', tokens and barriers: the frames come from the swaps, the tokens and barriers from the token
  model, so the two are checked against each other. Two accesses StinkyTofu finds touching one
  storage within one frame node (`gap=0`) share a token; across nodes a pair spans a later trip or
  a skipped path, where the static tokens name the buffers of the program-order path. And every
  cross-agent hazard is covered by a barrier the kernel holds, on every path to its consumer (the
  `coverage` records of StinkyTofu's `GirFrameCoverageDumpPass`).

Usage: `python -m tensilelite.Components.GirFrame.FrameDiff DIR` compares every
`<kernel>.frontend.gfd` in DIR with its `<kernel>.backend.gfd`. A pair it cannot read is an error
of that kernel (D). It exits 0 when every kernel compares clean, 1 when one has an error, and 2
when DIR holds no frontend dump.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

from .DumpFormat import CONTRACT_BEGIN, CONTRACT_END, DUMP_MARKER

ERROR = "ERROR"
WARN = "WARN"


@dataclass(frozen=True)
class Finding:
    severity: str
    check: str
    message: str

    def __str__(self):
        return "%s %s: %s" % (self.severity, self.check, self.message)


@dataclass
class Report:
    kernel: str = ""
    findings: list = field(default_factory=list)

    def add(self, severity, check, message):
        self.findings.append(Finding(severity, check, message))

    def errors(self, check=None):
        return [f for f in self.findings if f.severity == ERROR and check in (None, f.check)]

    def warnings(self, check=None):
        return [f for f in self.findings if f.severity == WARN and check in (None, f.check)]

    def __str__(self):
        head = "%s: %d error(s), %d warning(s)" % (self.kernel or "kernel", len(self.errors()),
                                                   len(self.warnings()))
        return "\n".join([head] + ["  " + str(f) for f in self.findings])


@dataclass
class Dump:
    """One `gir-frame-dump` section: its header fields, records by tag, and the contract lines."""
    header: dict
    records: dict = field(default_factory=dict)
    contract: list = field(default_factory=list)

    def of(self, tag):
        return self.records.get(tag, [])


def _fields(words):
    return dict(word.split("=", 1) for word in words if "=" in word)


def parse(text):
    """Every `gir-frame-dump` section of `text`, in order."""
    sections, current, in_contract = [], None, False
    for number, raw in enumerate(text.splitlines(), 1):
        words = raw.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] == DUMP_MARKER:
            current, in_contract = Dump(_fields(words[1:])), False
            sections.append(current)
        elif current is None:
            raise ValueError("line %d: a record precedes the %s marker" % (number, DUMP_MARKER))
        elif words[0] == CONTRACT_BEGIN:
            in_contract = True
        elif words[0] == CONTRACT_END:
            in_contract = False
        elif in_contract:
            current.contract.append(words)
        else:
            current.records.setdefault(words[0], []).append(_fields(words[1:]))
    return sections


def _ids(value):
    return () if value in ("-", "") else tuple(int(v) for v in value.split(","))


def _phases(value):
    return {} if value in ("-", "") else {
        int(g): int(p) for g, p in (pair.split(":") for pair in value.split(","))}


def _contract_records(lines):
    """The contract as a set of normalized records: values reduced modulo their ring."""
    rings, out = {}, set()
    for words in lines:
        if words[0] == "gen":
            fields = _fields(words[2:])
            rings[int(words[1])] = int(fields["ring"])
            out.add(("gen", int(words[1]), int(fields["ring"]), int(fields["entry"])))
    for words in lines:
        fields = _fields(words[1:])
        if words[0] == "incoming":
            gen = int(fields["gen"])
            out.add(("incoming", int(fields["dst"]), int(fields["src"]), gen,
                     int(fields["value"]) % max(1, rings.get(gen, 1)),
                     int(fields.get("relative", 0)) != 0))
        elif words[0] == "edge":
            out.add(("edge", int(fields["src"]), int(fields["dst"]), int(fields["back"]) != 0))
        elif words[0] == "text":
            out.add(("text", int(fields["anchor"]), int(fields["gen"]), int(fields["phase"])))
        elif words[0] == "divergent":
            out.add(("divergent", fields["label"]))
    return out


def _backend(sections):
    """Merge the backend sections: one per region function, the last one winning if a pipeline
    ran a function twice."""
    by_function = {}
    for section in sections:
        by_function[section.header.get("function", "")] = section
    return list(by_function.values())


def _check_structure(report, front, backs):
    for back in backs:
        for block in back.of("block"):
            anchors = _ids(block["anchors"])
            if len(anchors) > 1:
                report.add(ERROR, "S", "physical block %s holds actions of anchors %s; StinkyTofu "
                           "keys every edge out of it on one of them" % (block["label"],
                                                                          list(anchors)))
    allowed = {(int(e["src"]), int(e["dst"]), e["back"] == "1") for e in front.of("edge")}
    physical = {(int(t["src"]), int(t["dst"]), t["back"] == "1")
                for back in backs for t in back.of("transition")}
    for source, destination, crossed in sorted(physical - allowed):
        if source == destination and not crossed:
            report.add(ERROR, "S", "anchor %d is entered again without a back edge: a second "
                       "physical copy of one GIR block, so its frame never advances" % source)
        else:
            report.add(ERROR, "S", "physical transition %d -> %d%s is not a GIR edge"
                       % (source, destination, " (back edge)" if crossed else ""))
    for source, destination, crossed in sorted(allowed - physical):
        report.add(WARN, "S", "GIR edge %d -> %d%s has no physical transition"
                   % (source, destination, " (back edge)" if crossed else ""))


def _realized(backs):
    return {int(a["id"]) for back in backs for a in back.of("action")}


def _check_actions(report, front, backs):
    stat = (front.of("stat") or [None])[0]
    realized = _realized(backs)
    if stat is None:
        return
    tagged = {int(a["id"]) for a in front.of("action")}
    for action in sorted(tagged - realized):
        report.add(ERROR, "A", "action %d is stamped in TensileLite but StinkyTofu realizes no "
                   "instruction of it" % action)
    for action in sorted(realized - tagged):
        report.add(ERROR, "A", "StinkyTofu realizes action %d, which TensileLite never stamped"
                   % action)
    counts = {int(b.header.get("action_tag_count", -1)) for b in backs} - {-1}
    for count in sorted(counts):
        if count != int(stat["tagged"]):
            report.add(ERROR, "A", "TensileLite stamped %s instructions, the converter counted %d"
                       % (stat["tagged"], count))
    for record in front.of("untagged"):
        report.add(ERROR, "A", "%s in module %s carries no GirActionData, so StinkyTofu cannot "
                   "see what it touches" % (record["type"], record["module"]))


def _check_frames(report, front, backs, anchor_of_label):
    want = _contract_records(front.contract)
    for back in backs:
        got = _contract_records(back.contract)
        for record in sorted(want - got, key=str):
            report.add(ERROR, "F", "StinkyTofu's contract lacks %s" % (record,))
        for record in sorted(got - want, key=str):
            report.add(ERROR, "F", "StinkyTofu's contract has an extra %s" % (record,))
    data = _ids((front.of("gens") or [{"data": "-"}])[0]["data"])
    expected = {}
    for frame in front.of("frame"):
        phases = _phases(frame["phases"])
        expected.setdefault(anchor_of_label[frame["block"]], set()).add(
            tuple(phases.get(g, 0) for g in data))
    derived = {}
    for back in backs:
        anchor = {b["label"]: b["anchor"] for b in back.of("block")}
        for frame in back.of("frame"):
            if anchor.get(frame["block"], "-") == "-":
                continue
            phases = _phases(frame["phases"])
            derived.setdefault(int(anchor[frame["block"]]), set()).add(
                tuple(phases.get(g, 0) for g in data))
    for anchor in sorted(set(expected) | set(derived)):
        want, got = expected.get(anchor), derived.get(anchor)
        if want != got:
            report.add(ERROR, "F", "anchor %d runs under frames %s in TensileLite but %s in "
                       "StinkyTofu (generations %s)"
                       % (anchor, "none" if want is None else sorted(want),
                          "none" if got is None else sorted(got), list(data)))


def _check_tokens(report, front, backs):
    tokens = {int(a["id"]): set(_ids(a.get("tokens", "-"))) for a in front.of("action")}
    for back in backs:
        for hazard in back.of("hazard"):
            if hazard["gap"] != "0":
                continue
            producer, consumer = int(hazard["prod"]), int(hazard["cons"])
            if tokens.get(producer, set()) & tokens.get(consumer, set()):
                continue
            report.add(ERROR, "Z'", "StinkyTofu finds %s %d -> %d on storage %s within one frame "
                       "node, but their tokens %s and %s share none: the frame and the tokens "
                       "disagree about which buffer one of them touches"
                       % (hazard["kind"], producer, consumer, hazard.get("storage", "?"),
                          sorted(tokens.get(producer, ())), sorted(tokens.get(consumer, ()))))
        for cover in back.of("coverage"):
            hazard = "cross-agent %s %s -> %s on storage %s" % (cover["kind"], cover["prod"],
                                                                 cover["cons"], cover["storage"])
            if cover["unfenced"] == "1":
                report.add(ERROR, "Z'", "%s reaches its consumer on a path no barrier of the "
                           "kernel covers" % hazard)
            elif cover["paths"] == "0":
                report.add(WARN, "Z'", "StinkyTofu found no path for %s" % hazard)


def compare(frontend_text, backend_text, kernel=""):
    """The `Report` of one kernel's two dumps."""
    report = Report(kernel)
    fronts = parse(frontend_text)
    if len(fronts) != 1 or fronts[0].header.get("side") != "frontend":
        raise ValueError("expected exactly one frontend section, got %d" % len(fronts))
    front = fronts[0]
    backs = [s for s in _backend(parse(backend_text)) if s.header.get("side") == "backend"]
    if not backs:
        report.add(ERROR, "A", "StinkyTofu wrote no frame dump: the GIR passes never ran")
        return report
    anchor_of_label = {b["label"]: int(b["anchor"]) for b in front.of("block")
                       if b["anchor"] != "-"}
    _check_structure(report, front, backs)
    _check_actions(report, front, backs)
    _check_frames(report, front, backs, anchor_of_label)
    _check_tokens(report, front, backs)
    return report


def compare_files(frontend_path, backend_path):
    def read(path):
        if not os.path.exists(path):
            return ""
        with open(path, encoding="utf-8") as dump:
            return dump.read()
    kernel = os.path.basename(frontend_path)[:-len(".frontend.gfd")]
    return compare(read(frontend_path), read(backend_path), kernel)


def compare_directory(directory):
    """`[Report]` for every kernel that wrote a frontend dump into `directory`."""
    reports = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(".frontend.gfd"):
            base = os.path.join(directory, name[:-len(".frontend.gfd")])
            try:
                reports.append(compare_files(base + ".frontend.gfd", base + ".backend.gfd"))
            except (KeyError, ValueError, OSError) as error:
                report = Report(os.path.basename(base))
                report.add(ERROR, "D", "the dumps cannot be compared: %r" % (error,))
                reports.append(report)
    return reports


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or not os.path.isdir(argv[0]):
        print("usage: python -m tensilelite.Components.GirFrame.FrameDiff DIR", file=sys.stderr)
        return 2
    reports = compare_directory(argv[0])
    if not reports:
        print("no <kernel>.frontend.gfd in %s" % argv[0], file=sys.stderr)
        return 2
    for report in reports:
        print(report)
    return 1 if any(r.errors() for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
