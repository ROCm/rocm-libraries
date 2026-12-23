# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The linker's response-file threshold against what execve actually charges."""

import os
import subprocess

import pytest

from tensilelite.Toolchain.Component import _POINTER_BYTES, Linker

pytestmark = pytest.mark.unit

if os.name == "nt":
    pytest.skip("response file is unconditional on Windows", allow_module_level=True)


@pytest.fixture
def guard():
    """`_use_response_file` alone -- constructing a Linker would validate a toolchain."""
    return Linker.__new__(Linker)._use_response_file


def _objects(pathLen, count):
    return ["/" + "x" * (pathLen - 1)] * count


def _fits(args):
    """Whether execve accepts this argv, asked of the kernel rather than modelled."""
    try:
        subprocess.check_output(["/bin/true", *args])
    except OSError as exc:                      # errno 7, E2BIG
        return False
    except subprocess.CalledProcessError:
        pass
    return True


@pytest.mark.parametrize("pathLen", [150, 275, 330])
def test_the_guard_trips_before_execve_refuses_the_command(guard, pathLen):
    """The threshold must be reached no later than the kernel's, at any path length.

    Binary-searched against the real limit: a modelled bound that is a few entries
    late still fails every build whose link lands in the gap.
    """
    lo, hi = 1, 60000
    while lo < hi:
        mid = (lo + hi) // 2
        if _fits(_objects(pathLen, mid)):
            lo = mid + 1
        else:
            hi = mid
    refused = lo
    assert not _fits(_objects(pathLen, refused)), "binary search did not land on the limit"
    assert guard(_objects(pathLen, refused)), \
        "execve refuses %d objects of %d chars but the guard still passes them through" \
        % (refused, pathLen)


def _largest_accepted(guard, pathLen):
    """The most objects of `pathLen` the guard still passes through."""
    lo, hi = 1, 200000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if guard(_objects(pathLen, mid)):
            hi = mid - 1
        else:
            lo = mid
    return lo


def _length_only(args):
    """The check this replaced, which weighed argv text against the budget alone."""
    return sum(len(arg) for arg in args) + len(args) - 1 >= os.sysconf("SC_ARG_MAX")


@pytest.mark.parametrize("pathLen", [150, 275, 330])
def test_a_command_the_length_only_check_allowed_is_refused_by_execve(guard, pathLen):
    """At the old threshold's own edge the kernel already says no.

    The budget covers more than argv text, so the largest command that check
    allowed was always past the real limit -- the window it opened is the defect,
    not its width.
    """
    atEdge = _objects(pathLen, _largest_accepted(_length_only, pathLen))
    assert not _fits(atEdge), "execve accepts it; there is nothing to catch"
    assert guard(atEdge)


def test_the_environment_counts_against_the_same_budget(guard, monkeypatch):
    """execve bills argv and envp together, so the threshold moves with the environment."""
    args = _objects(275, _largest_accepted(guard, 275))
    assert not guard(args), "sized to sit just under the threshold"
    monkeypatch.setenv("TENSILE_TEST_PADDING", "p" * 200_000)
    assert guard(args), "the guard ignored a 200 KB environment"


def test_each_entry_is_charged_a_pointer_and_not_only_its_text(guard):
    """An entry costs its text plus a pointer, so short paths exhaust the budget sooner.

    At link scale this is the dominant omission: 19k objects carry 152 KB of
    pointers, which is what put a passing length check over the real limit. Short
    paths make it visible -- the shorter the path, the larger the pointer array
    behind the same number of bytes.
    """
    pathLen = 100
    argMax = os.sysconf("SC_ARG_MAX")
    allowed = _largest_accepted(guard, pathLen)
    textOnly = argMax // (pathLen + 1)          # what a text-only budget would permit
    assert allowed < textOnly, \
        "the guard allowed %d entries, as many as text alone would buy" % allowed
    assert allowed * (pathLen + 1 + _POINTER_BYTES) <= argMax, \
        "the largest allowed command does not fit once its pointers are counted"
