# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The line format the two halves of the GIR frame differential share.

TensileLite writes the frontend half (`LegacyDump`), StinkyTofu's `GirFrameDumpPass` the backend
half, and `FrameDiff` compares them. Every record is `tag key=value ...`, the style of the
`gir-frame-contract` text, so a value never contains a space and a list is comma-separated (`-`
when empty).
"""

DUMP_MARKER = "gir-frame-dump"
CONTRACT_MARKER = "gir-frame-contract"
CONTRACT_BEGIN = "contract-begin"
CONTRACT_END = "contract-end"


def join(values) -> str:
    """A record list: comma-separated, `-` when empty."""
    values = [str(v) for v in values]
    return ",".join(values) if values else "-"


def contractText(contract) -> str:
    """A `FrameContract` as the `gir-frame-contract` text `parseGirFrameContract` reads."""
    lines = [CONTRACT_MARKER]
    for generation in sorted(contract.generations.values()):
        lines.append("gen %d ring=%d entry=%d" % (generation.id, generation.ring, generation.entry))
    for incoming in contract.incomings:
        lines.append("incoming dst=%d src=%d gen=%d value=%d relative=%d" % incoming)
    for need in contract.requires:
        lines.append("requires dst=%d src=%d gen=%d values=%s"
                     % (need.dst, need.src, need.gen, join(need.values)))
    for edge in contract.cfgEdges:
        lines.append("edge src=%d dst=%d back=%d" % edge)
    for text in contract.texts:
        lines.append("text anchor=%d gen=%d phase=%d" % text)
    lines += ["divergent label=%s" % label for label in contract.divergentLabels]
    return "\n".join(lines) + "\n"
