# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The library client step finds the solutions of a lazy library in its shards."""

import types

import pytest

from tensilelite.ClientWriter import librarySolutions, writeClientConfig


def test_library_solutions_include_the_shards() -> None:
    """A lazy master holds no solutions itself; its shards hold them.

    Returns:
        None.

    Raises:
        AssertionError: If a solution is missed or the master's come second.
    """
    eager = types.SimpleNamespace(solutions={0: "a", 1: "b"})
    assert librarySolutions(eager) == ["a", "b"]

    lazy = types.SimpleNamespace(
        solutions={},
        lazyLibraries={"shardA": types.SimpleNamespace(solutions={2: "c"}),
                       "shardB": types.SimpleNamespace(solutions={3: "d", 4: "e"})})
    assert librarySolutions(lazy) == ["c", "d", "e"]

    both = types.SimpleNamespace(solutions={0: "a"},
                                 lazyLibraries={"shard": types.SimpleNamespace(solutions={1: "b"})})
    assert librarySolutions(both) == ["a", "b"]


def test_a_library_with_no_solution_in_any_shard_is_rejected(tmp_path) -> None:
    """The client step still fails when neither the master nor a shard has a solution.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the empty library is accepted.
    """
    empty = types.SimpleNamespace(solutions={},
                                  lazyLibraries={"shard": types.SimpleNamespace(solutions={})})
    with pytest.raises(RuntimeError, match="No valid solutions found"):
        writeClientConfig(False, [], None, None, None, None, None, "step", str(tmp_path), empty,
                          [], False, 0, "gfx950", libraryFile="lib.yaml")
