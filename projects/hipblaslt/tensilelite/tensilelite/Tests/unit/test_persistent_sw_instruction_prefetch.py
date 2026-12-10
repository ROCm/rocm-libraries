# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Software instruction prefetch on persistent StaticGrid kernels (DataParallel, StreamK), gfx1250.

A non-persistent gfx1250 kernel resolves SwInstructionPrefetch Auto to Absolute: one
burst at kernel entry, on a base SGPR triple held until label_MultiGemmEnd. A persistent
kernel resolves Auto to Relative and rejects an explicit Absolute.

What Relative emits in a persistent kernel is pinned here on emitted kernels:

- a PC-relative burst at kernel entry, before the tile head, reaching past the unroll loop;
- nothing inside the unroll loop;
- in a kernel larger than the entry burst reaches, rolling prefetches along the store
  paths and at the tile close, all inside the per-tile body, so every tile runs them;
- no SGPR: the peak is the peak of the kernel with the prefetch off.

Kernels are assembled for gfx1250 and the gfx1250-strict stepping.
"""

import copy
import re

import pytest

from persistent_static_grid_helpers import (  # noqa: F401  (target is a fixture)
    _MODES, _NON_PERSISTENT, _PROBLEMS, _assemble, _derive, _emit, _index, _instructions, target)

pytestmark = pytest.mark.unit

_AUTO, _OFF, _RELATIVE, _ABSOLUTE = -1, 0, 1, 2
_WIDE = [16, 16, 128, 1, 1, 4, 4, 2, 2]
# name -> (overrides, larger than the entry burst reaches)
_KERNELS = {
    "f8": ({}, False),
    "f8-wide": (dict(mi=_WIDE), True),
    "mxf8-wide": (dict(_PROBLEMS["mxf8"], mi=_WIDE), True),
}
_CASES = [(mode, kernel, sia) for mode in _MODES for kernel in _KERNELS for sia in (0, 4)]
_IDS = ["%s-%s-ScheduleIterAlg%d" % case for case in _CASES]
_RELATIVE_PREFETCH = "s_prefetch_inst_pc_rel "
_ENABLE = re.compile(r"s_setreg_imm32_b32 hwreg\(1, ?24, ?1\), 1", re.IGNORECASE)


def _generate(target, assembler, capsys, mode, kernel, sia, prefetch):
    overrides = dict(_MODES[mode] if mode else _NON_PERSISTENT, ScheduleIterAlg=sia, HalfPLR=0,
                     PrefetchGlobalRead=2, SwInstructionPrefetch=prefetch,
                     **copy.deepcopy(_KERNELS[kernel][0]))
    solution, out = _derive(target, assembler, capsys, **overrides)
    assert solution["Valid"], out
    return (solution,) + _emit(solution, assembler)


def _body(named):
    """Instruction lines, with the prefetch mode taken out of the kernel name."""
    return _instructions(re.sub(r"_SIPn?\d_", "_SIP_", named))


def _prefetches(lines, start, stop):
    return [line for line in lines[start:stop] if line.startswith("s_prefetch_inst")]


@pytest.mark.parametrize("mode,kernel,sia", _CASES, ids=_IDS)
def test_persistent_kernel_gets_relative_prefetch(target, assembler, capsys, tmp_path, mode, kernel, sia):
    _, writer, source, named = _generate(target, assembler, capsys, mode, kernel, sia, _AUTO)
    _, _, _, namedExplicit = _generate(target, assembler, capsys, mode, kernel, sia, _RELATIVE)
    _, writerOff, _, namedOff = _generate(target, assembler, capsys, mode, kernel, sia, _OFF)

    lines, linesOff = _body(named), _body(namedOff)
    assert lines == _body(namedExplicit), "Auto does not resolve to Relative"
    tile = _index(lines, "PersistentLoopStart")
    begin, end = _index(lines, "LoopBeginL"), _index(lines, "LoopEndL")
    close = _index(lines, "PersistentLoopClose")
    backEdge = next(i for i in range(close, len(lines)) if lines[i].startswith("s_setpc_b64"))

    everyPrefetch = _prefetches(lines, 0, len(lines))
    assert everyPrefetch and all(line.startswith(_RELATIVE_PREFETCH) for line in everyPrefetch)
    assert writer.states.swPrefetchAbsBaseSgpr == -1
    assert [line for line in lines if _ENABLE.fullmatch(line)], "SCALAR_PREFETCH_EN is not set"

    # The entry burst: consecutive, ascending, before the first tile.
    entry = _prefetches(lines, 0, tile)
    first = lines.index(entry[0])
    assert lines[first:first + len(entry)] == entry
    offsets = [int(line[len(_RELATIVE_PREFETCH):].split(",")[0]) for line in entry]
    assert offsets == sorted(offsets) and len(set(offsets)) == len(offsets) >= 4

    # Nothing in the unroll loop or in the per-tile setup ahead of it.
    assert not _prefetches(lines, tile, end)

    larger = _KERNELS[kernel][1]
    stores, atClose = _prefetches(lines, end, close), _prefetches(lines, close, backEdge)
    if larger:
        # Rolling prefetches inside the per-tile body: every tile runs them.
        assert stores and atClose
        assert set(stores + atClose) == {_RELATIVE_PREFETCH + "0, null, 31"}
    else:
        assert not stores and not atClose

    # With the prefetch off there is none, and the kernel holds the same SGPRs.
    assert not _prefetches(linesOff, 0, len(linesOff))
    assert not [line for line in linesOff if _ENABLE.fullmatch(line)]
    assert [line for line in lines if not line.startswith("s_prefetch_inst") and not _ENABLE.fullmatch(line)
            and not line.startswith("s_wait_xcnt")] == \
        [line for line in linesOff if not line.startswith("s_wait_xcnt")]
    assert writer.sgprPool.size() == writerOff.sgprPool.size() <= writer.states.regCaps["MaxSgpr"]
    _assemble(tmp_path, source, target[0])


@pytest.mark.parametrize("kernel", ["f8-wide", "mxf8-wide"])
def test_non_persistent_kernel_gets_absolute_prefetch(target, assembler, capsys, kernel):
    """The other side of the difference: Auto is Absolute, at kernel entry only."""
    _, writer, _, named = _generate(target, assembler, capsys, None, kernel, 4, _AUTO)
    lines = _instructions(named)
    assert writer.states.swPrefetchAbsBaseSgpr >= 0
    everyPrefetch = _prefetches(lines, 0, len(lines))
    assert everyPrefetch and all(line.startswith("s_prefetch_inst s[") for line in everyPrefetch)
    assert max(i for i, line in enumerate(lines) if line.startswith("s_prefetch_inst")) < _index(lines, "LoopBeginL")


@pytest.mark.parametrize("mode", _MODES)
def test_explicit_absolute_is_rejected_on_persistent_kernel(target, assembler, capsys, mode):
    """The reject leaves the derivation early; the solution still comes back, invalid."""
    solution, out = _derive(target, assembler, capsys, SwInstructionPrefetch=_ABSOLUTE, **_MODES[mode])
    assert not solution["Valid"]
    assert ("reject: SwInstructionPrefetch=2 (Absolute) is not supported on persistent kernels "
            "(TileProcessingStrategy=%s); use Auto(-1) or Relative(1)" % mode) in out
    accepted, out = _derive(target, assembler, capsys, SwInstructionPrefetch=_ABSOLUTE, **_NON_PERSISTENT)
    assert accepted["Valid"], out
