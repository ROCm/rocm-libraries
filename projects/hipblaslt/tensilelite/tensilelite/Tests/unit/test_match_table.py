# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""TensileCreateLibrary writes MatchTable.yaml keyed by SolutionUID."""

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit

M = importlib.import_module("tensilelite.create_library.run")


class TestBuildMatchTable:
    """buildMatchTable keys the dev-shim table by canonical SolutionUID."""

    @staticmethod
    def _solution(uid: int, src: str, local: int) -> SimpleNamespace:
        """Make a stand-in solution.

        Args:
            uid: SolutionUID.
            src: Logic file path.
            local: SolutionIndex inside the logic file.

        Returns:
            Namespace with the fields buildMatchTable reads.

        Raises:
            None.
        """
        return SimpleNamespace(solutionUid=uid, srcName=src, libraryLogicIndex=local)

    @staticmethod
    def _master(direct: list, lazy: list) -> SimpleNamespace:
        """Make a stand-in master library.

        Args:
            direct: Solutions held by the master itself.
            lazy: Solutions held by one lazy library.

        Returns:
            Namespace with ``solutions`` and ``lazyLibraries``.

        Raises:
            None.
        """
        return SimpleNamespace(
            solutions=dict(enumerate(direct)),
            lazyLibraries={"lazy": SimpleNamespace(solutions=dict(enumerate(lazy)))},
        )

    def test_master_and_lazy_solutions_are_keyed_by_uid(self) -> None:
        """Both direct and lazy solutions appear under canonical UID text.

        Args:
            None.

        Returns:
            None.

        Raises:
            AssertionError: If an entry is missing or keyed by index.
        """
        masters = {
            "gfx942": self._master(
                [self._solution(111, "a.yaml", 0)], [self._solution(222, "b.yaml", 4)]
            )
        }

        assert M.buildMatchTable(masters) == {
            "0u1n": ["a.yaml", 0],
            "0u3a": ["b.yaml", 4],
        }

    @staticmethod
    def _unstored(uid: int, src: str, local: int, index: int) -> SimpleNamespace:
        """Make a stand-in solution whose logic YAML stores no SolutionUID.

        Args:
            uid: UID drawn for this build.
            src: Logic file path.
            local: SolutionIndex inside the logic file.
            index: Library solution index.

        Returns:
            Namespace with the fields both table builders read.

        Raises:
            None.
        """
        return SimpleNamespace(
            solutionUid=uid,
            solutionUidStored=False,
            srcName=src,
            libraryLogicIndex=local,
            index=index,
        )

    def test_logic_without_stored_uids_is_keyed_by_the_drawn_uids(self) -> None:
        """Logic with no stored UIDs, such as hipSPARSELt's, still gets a UID-keyed table.

        Args:
            None.

        Returns:
            None.

        Raises:
            AssertionError: If an entry is missing or keyed by index.
        """
        masters = {
            "gfx950": self._master(
                [self._unstored(111, "a.yaml", 0, 0), self._unstored(222, "a.yaml", 1, 1)], []
            )
        }

        assert M.buildSolutionUidMappings(masters) == {"gfx950": {111: 0, 222: 1}}
        assert M.buildMatchTable(masters) == {"0u1n": ["a.yaml", 0], "0u3a": ["a.yaml", 1]}

    def test_a_redrawn_uid_is_the_one_in_the_table(self) -> None:
        """A drawn UID that collides is redrawn, and the table holds the new one.

        Args:
            None.

        Returns:
            None.

        Raises:
            AssertionError: If the table keeps the colliding UID for both solutions.
        """
        stored = SimpleNamespace(
            solutionUid=111,
            solutionUidStored=True,
            srcName="a.yaml",
            libraryLogicIndex=0,
            index=0,
        )
        drawn = self._unstored(111, "b.yaml", 0, 1)
        masters = {"gfx950": self._master([stored, drawn], [])}

        M.buildSolutionUidMappings(masters)
        table = M.buildMatchTable(masters)

        assert drawn.solutionUid != 111
        assert table["0u1n"] == ["a.yaml", 0]
        assert len(table) == 2
        assert [table[M.encode_solution_uid(drawn.solutionUid)]] == [["b.yaml", 0]]

    def test_same_location_in_two_archs_is_one_entry_without_warning(self) -> None:
        """A solution shared by two architectures is listed once.

        Args:
            None.

        Returns:
            None.

        Raises:
            AssertionError: If the entry is duplicated or a warning is printed.
        """
        shared = self._solution(111, "a.yaml", 0)
        masters = {
            "gfx942": self._master([shared], []),
            "gfx950": self._master([shared], []),
        }

        with patch.object(M, "printWarning") as warn:
            table = M.buildMatchTable(masters)

        assert table == {"0u1n": ["a.yaml", 0]}
        warn.assert_not_called()

    def test_conflicting_locations_are_left_out_and_warned(self) -> None:
        """One UID naming two logic locations is left out of the table, with a warning.

        Args:
            None.

        Returns:
            None.

        Raises:
            AssertionError: If either location is kept or no warning is printed.
        """
        masters = {
            "gfx942": self._master([self._solution(111, "a.yaml", 0)], []),
            "gfx950": self._master(
                [self._solution(111, "b.yaml", 2), self._solution(112, "b.yaml", 3)], []
            ),
        }

        with patch.object(M, "printWarning") as warn:
            table = M.buildMatchTable(masters)

        assert table == {"0u1o": ["b.yaml", 3]}
        warn.assert_called_once()
        message = warn.call_args.args[0]
        assert "0u1n" in message and "gfx942" in message and "gfx950" in message


class TestSplitBuildMatchTable:
    """A fan-out's children each write their UID locations; the parent merges them."""

    def test_merge_keeps_each_location_once(self) -> None:
        """Locations from two parts are merged without duplicates.

        Args:
            None.

        Returns:
            None.

        Raises:
            AssertionError: If a location is duplicated or lost.
        """
        merged = M.mergeMatchTableLocations(
            [
                {"0u1n": [["a.yaml", 0, "gfx1250"]], "0u1o": [["c.yaml", 1, "gfx1250"]]},
                {"0u1n": [["a.yaml", 0, "gfx1250-strict"]], "0u1p": [["d.yaml", 4, "gfx1250-strict"]]},
            ]
        )

        assert merged == {
            "0u1n": [["a.yaml", 0, "gfx1250"]],
            "0u1o": [["c.yaml", 1, "gfx1250"]],
            "0u1p": [["d.yaml", 4, "gfx1250-strict"]],
        }

    def test_parent_writes_the_union_and_drops_a_uid_two_groups_place_apart(
        self, tmp_path, monkeypatch
    ) -> None:
        """The merged table holds every group's UIDs, and the parts are removed.

        A UID each group places in a different logic file is left out, as in a
        single run.

        Args:
            tmp_path: Directory the build runs in.
            monkeypatch: Changes into tmp_path.

        Returns:
            None.

        Raises:
            AssertionError: If a group's UID is missing, the ambiguous UID is kept,
                or a part file is left behind.
        """
        monkeypatch.chdir(tmp_path)
        groups = [["gfx1250"], ["gfx1250-strict"]]
        M.LibraryIO.write(
            M.matchTablePartName("gfx1250"),
            {"0u1n": [["a.yaml", 0, "gfx1250"]], "0u1q": [["e.yaml", 0, "gfx1250"]]},
        )
        M.LibraryIO.write(
            M.matchTablePartName("gfx1250-strict"),
            {"0u1o": [["b.yaml", 1, "gfx1250-strict"]], "0u1q": [["f.yaml", 0, "gfx1250-strict"]]},
        )

        with patch.object(M, "printWarning") as warn:
            M.writeMergedMatchTable(groups)

        table = M.LibraryIO.readYAML(str(tmp_path / "MatchTable.yaml"))
        assert table == {"0u1n": ["a.yaml", 0], "0u1o": ["b.yaml", 1]}
        warn.assert_called_once()
        assert not list(tmp_path.glob("MatchTable.*.part.yaml"))

    def test_part_names_differ_per_group(self) -> None:
        """The two groups of a stepping fan-out write different part files.

        Args:
            None.

        Returns:
            None.

        Raises:
            AssertionError: If the names collide or leave the directory.
        """
        a = M.matchTablePartName("gfx1250")
        b = M.matchTablePartName("gfx1250-strict")
        assert a != b
        assert "/" not in M.matchTablePartName("gfx1250/..;gfx942[cu=228]")
