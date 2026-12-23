# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The next-tile fill of a gfx1250 TDM kernel that prefetches across persistent tiles (PAP).

At PrefetchGlobalRead 2 the NGLL moves the TDM descriptors on to LDS1, the buffer it reads, and no
TDM load follows until the fill prefetchAcrossPersistent issues before the last no-load loop. That
fill overwrites LDS1, so its memory token must name LDS1: the token barrier pass fences the fill
from the reads of LDS1 by that token, and PAP skips its own barrier there. The last NLL reads LDS0,
which the main loop's last TDM load wrote, so those reads must wait for that load. CPU-only:
nothing runs on a GPU.
"""

import os
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx1250",
    "pap_tdm_fill_barrier.yaml",
)

#: The PrefetchLocalRead of each of the config's problems, by problem index.
_PREFETCH_LOCAL_READ = (0, 1)

_EACH_PROBLEM = pytest.mark.parametrize("problem", range(len(_PREFETCH_LOCAL_READ)),
                                        ids=lambda problem: "plr%d" % _PREFETCH_LOCAL_READ[problem])


@pytest.fixture(scope="module")
def kernels():
    emitted = {}
    for problem in range(len(_PREFETCH_LOCAL_READ)):
        results = emit_kernels_from_config(_CONFIG, limit=1, arch="gfx1250", problem_index=problem)
        assert len(results) == 1
        _base, source, error = results[0]
        assert error == 0
        emitted[problem] = [line.strip() for line in source.splitlines()]
    return emitted


def _token(line):
    match = re.search(r"\bsync (LDS\d)\b", line)
    return match.group(1) if match else None


def _fill(lines):
    """The index of the next-tile fill: the first TDM load after the PAP descriptor refresh."""
    refresh = next((i for i, line in enumerate(lines)
                    if "restore PAP LDS bank after descriptor refresh" in line), None)
    assert refresh is not None, "no PAP descriptor refresh"
    fill = next((i for i in range(refresh, len(lines)) if lines[i].startswith("tensor_load_to_lds")),
                None)
    assert fill is not None, "no TDM load after the PAP descriptor refresh"
    return fill


def _last(lines, end, prefix, token=None):
    """The index of the last line before `end` that starts with `prefix` and, when `token` is given,
    carries it; None if there is none."""
    return max((i for i in range(end) if lines[i].startswith(prefix)
                and (token is None or _token(lines[i]) == token)), default=None)


def _completes(lines, op, end, kind, counter):
    """Whether the instruction at `op` has completed by line `end`. LDS instructions and TDM loads
    complete in the order they are issued, so an s_wait_`counter` N leaves only the last N
    instructions of `kind` in flight: `op` has completed once N is at most the number issued after
    it."""
    issued = 0
    for line in lines[op + 1:end]:
        if line.startswith(kind):
            issued += 1
        match = re.match(r"s_wait_%s (\d+)" % counter, line)
        if match and int(match.group(1)) <= issued:
            return True
    return False


@_EACH_PROBLEM
def test_the_problem_is_a_pap_kernel_at_prefetch_global_read_2(kernels, problem):
    lines = kernels[problem]
    name = next(line.split()[1] for line in lines if line.startswith(".globl "))
    for field in ("_PAP1_", "_PGR2_", "_PLR%d_" % _PREFETCH_LOCAL_READ[problem], "_TDMI3_"):
        assert field in name


@_EACH_PROBLEM
def test_the_fill_carries_the_token_of_the_buffer_it_overwrites(kernels, problem):
    lines = kernels[problem]
    assert _token(lines[_fill(lines)]) == "LDS1"


@_EACH_PROBLEM
def test_every_wave_meets_at_a_barrier_between_its_reads_of_the_buffer_and_the_fill(kernels, problem):
    lines = kernels[problem]
    fill = _fill(lines)
    read = _last(lines, fill, "ds_load", "LDS1")
    assert read is not None, "no read of LDS1 before the fill"
    assert any(line.startswith("s_barrier_wait") for line in lines[read:fill]), \
        "no barrier between the last read of LDS1 and the fill that overwrites it"


@_EACH_PROBLEM
def test_each_wave_finishes_its_reads_of_the_buffer_before_the_barrier(kernels, problem):
    lines = kernels[problem]
    barrier = _last(lines, _fill(lines), "s_barrier_wait")
    assert barrier is not None, "no barrier before the fill"
    read = _last(lines, barrier, "ds_load", "LDS1")
    assert read is not None, "no read of LDS1 before the barrier that comes before the fill"
    assert _completes(lines, read, barrier, "ds_", "dscnt"), \
        "a wave can reach the barrier while its last read of LDS1 is in flight"


@_EACH_PROBLEM
def test_the_reads_of_lds0_wait_for_the_tdm_load_that_wrote_it(kernels, problem):
    lines = kernels[problem]
    load = _last(lines, _fill(lines), "tensor_load_to_lds")
    assert load is not None and _token(lines[load]) == "LDS0", \
        "the last TDM load before the fill does not write LDS0"
    read = next((i for i in range(load + 1, len(lines))
                 if lines[i].startswith("ds_load") and _token(lines[i]) == "LDS0"), None)
    assert read is not None, "no read of LDS0 after the last TDM load before the fill"
    assert any(_completes(lines, load, i, "tensor_load_to_lds", "tensorcnt")
               for i in range(load + 1, read) if lines[i].startswith("s_barrier_wait")), \
        "a wave can read LDS0 before every wave's TDM load into it has landed"
