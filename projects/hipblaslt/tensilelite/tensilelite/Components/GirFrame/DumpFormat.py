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


def contractText(generations, incomings, edges) -> str:
    """A recorded frame's contract as the `gir-frame-contract` text `parseGirFrameContract` reads:
    `generations` with an `id`, a `ring` and an `entry` each, `incomings` as `(destination,
    source, generation, value)`, every one relative, and `edges` as `(source, destination,
    back)`."""
    lines = [CONTRACT_MARKER]
    for generation in sorted(generations, key=lambda g: g.id):
        lines.append("gen %d ring=%d entry=%d" % (generation.id, generation.ring, generation.entry))
    for destination, source, gen, value in incomings:
        lines.append("incoming dst=%d src=%d gen=%d value=%d relative=1"
                     % (destination, source, gen, value))
    for source, destination, crossed in edges:
        lines.append("edge src=%d dst=%d back=%d" % (source, destination, int(crossed)))
    return "\n".join(lines) + "\n"
