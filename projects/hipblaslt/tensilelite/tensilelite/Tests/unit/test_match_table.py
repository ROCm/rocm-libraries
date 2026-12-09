# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""TensileCreateLibrary writes MatchTable.yaml keyed by SolutionUID."""

import importlib
import os
from pathlib import Path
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
        """The merged table holds every group's UIDs.

        A UID each group places in a different logic file is left out, as in a
        single run.

        Args:
            tmp_path: Directory the build runs in.
            monkeypatch: Changes into tmp_path.

        Returns:
            None.

        Raises:
            AssertionError: If a group's UID is missing, the ambiguous UID is kept,
                or the merge writes anything besides the table.
        """
        monkeypatch.chdir(tmp_path)
        groups = [["gfx1250"], ["gfx1250-strict"]]
        parts = tmp_path / "parts"
        parts.mkdir()
        M.LibraryIO.write(
            str(parts / M.matchTablePartName("gfx1250")),
            {"0u1n": [["a.yaml", 0, "gfx1250"]], "0u1q": [["e.yaml", 0, "gfx1250"]]},
        )
        M.LibraryIO.write(
            str(parts / M.matchTablePartName("gfx1250-strict")),
            {"0u1o": [["b.yaml", 1, "gfx1250-strict"]], "0u1q": [["f.yaml", 0, "gfx1250-strict"]]},
        )

        with patch.object(M, "printWarning") as warn:
            M.writeMergedMatchTable(groups, str(parts))

        table = M.LibraryIO.readYAML(str(tmp_path / "MatchTable.yaml"))
        assert table == {"0u1n": ["a.yaml", 0], "0u1o": ["b.yaml", 1]}
        warn.assert_called_once()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["MatchTable.yaml", "parts"]

    def test_the_parent_merges_the_parts_its_children_write(self, tmp_path, monkeypatch) -> None:
        """The part each fan-out child writes is the one the parent reads for its group.

        A child publishes no table of its own; the parent's table holds the UIDs
        of every group, a group of two specs included.

        Args:
            tmp_path: Directory the build runs in.
            monkeypatch: Changes into tmp_path and sets the fan-out environment.

        Returns:
            None.

        Raises:
            AssertionError: If a child publishes a table, or the parent's table
                misses a group's UID.
        """
        monkeypatch.chdir(tmp_path)
        parts = tmp_path / "parts"
        parts.mkdir()
        monkeypatch.setenv(M._GROUP_BUILD_ENV, "1")
        monkeypatch.setenv(M._MATCH_TABLE_PARTS_ENV, str(parts))
        solution = TestBuildMatchTable._solution
        master = TestBuildMatchTable._master
        children = {
            "gfx1250": {"gfx1250": master([solution(111, "a.yaml", 0)], [])},
            "gfx1250-strict;gfx942": {
                "gfx1250-strict": master([], [solution(222, "b.yaml", 3)]),
                "gfx942": master([solution(333, "c.yaml", 1)], []),
            },
        }

        for architecture, masters in children.items():
            M._writeMatchTableOutput({"Architecture": architecture}, masters)
        assert not (tmp_path / "MatchTable.yaml").exists()

        M.writeMergedMatchTable([spec.split(";") for spec in children], str(parts))

        assert M.LibraryIO.readYAML(str(tmp_path / "MatchTable.yaml")) == {
            "0u1n": ["a.yaml", 0],
            "0u3a": ["b.yaml", 3],
            "0u5N": ["c.yaml", 1],
        }

    def test_two_builds_in_one_directory_keep_their_parts_apart(
        self, tmp_path, monkeypatch
    ) -> None:
        """Two fan-outs for the same groups, started in one directory, each merge their own parts.

        Merging the first build's parts neither reads nor removes the second's,
        and each merge publishes its own table.

        Args:
            tmp_path: Directory both builds run in.
            monkeypatch: Changes into tmp_path.

        Returns:
            None.

        Raises:
            AssertionError: If one build reads or removes the other's parts.
        """
        monkeypatch.chdir(tmp_path)
        groups = [["gfx1250"], ["gfx1250-strict"]]
        builds = {}
        for name, uid in (("first", "0u1n"), ("second", "0u1o")):
            builds[name] = tmp_path / name
            builds[name].mkdir()
            for group in groups:
                M.LibraryIO.write(
                    str(builds[name] / M.matchTablePartName(group[0])),
                    {uid: [[f"{name}.yaml", 0, group[0]]]},
                )

        M.writeMergedMatchTable(groups, str(builds["first"]))
        assert M.LibraryIO.readYAML("MatchTable.yaml") == {"0u1n": ["first.yaml", 0]}
        assert len(list(builds["second"].iterdir())) == 2

        M.writeMergedMatchTable(groups, str(builds["second"]))
        assert M.LibraryIO.readYAML("MatchTable.yaml") == {"0u1o": ["second.yaml", 0]}

    def test_a_failed_publish_leaves_the_table_and_no_staged_file(
        self, tmp_path, monkeypatch
    ) -> None:
        """A table that fails to write does not replace the published one.

        Args:
            tmp_path: Directory the build runs in.
            monkeypatch: Changes into tmp_path and makes the write fail.

        Returns:
            None.

        Raises:
            AssertionError: If the old table is changed or a staged file is left.
        """
        monkeypatch.chdir(tmp_path)
        M.publishMatchTable({"0u1n": ["a.yaml", 0]})

        def _fail(filename: str, data: dict, **_kwargs: bool) -> None:
            """Write part of the file, then fail.

            Args:
                filename: The staged file.
                data: Unused table.
                **_kwargs: Unused document marker options.

            Returns:
                None.

            Raises:
                OSError: Always.
            """
            Path(filename).write_text("---\n0u1o: [b.yaml")
            raise OSError("disk full")

        monkeypatch.setattr(M.LibraryIO, "writeYAML", _fail)
        with pytest.raises(OSError, match="disk full"):
            M.publishMatchTable({"0u1o": ["b.yaml", 1]})

        monkeypatch.undo()
        assert M.LibraryIO.readYAML(str(tmp_path / "MatchTable.yaml")) == {"0u1n": ["a.yaml", 0]}
        assert [p.name for p in tmp_path.iterdir()] == ["MatchTable.yaml"]

    def test_publish_keeps_the_mode_of_the_table_it_replaces(self, tmp_path, monkeypatch) -> None:
        """A replaced table keeps its mode, so whoever could read it still can.

        Args:
            tmp_path: Directory the build runs in.
            monkeypatch: Changes into tmp_path.

        Returns:
            None.

        Raises:
            AssertionError: If the new table takes another mode.
        """
        monkeypatch.chdir(tmp_path)
        table = tmp_path / "MatchTable.yaml"
        table.write_text("0u1n: [a.yaml, 0]\n")
        table.chmod(0o644)

        M.publishMatchTable({"0u1o": ["b.yaml", 1]})

        assert M.LibraryIO.readYAML(str(table)) == {"0u1o": ["b.yaml", 1]}
        assert table.stat().st_mode & 0o777 == 0o644

    @pytest.mark.parametrize("umask", [0o022, 0o027], ids=["umask022", "umask027"])
    def test_a_new_table_honors_the_umask(self, tmp_path, monkeypatch, umask) -> None:
        """A first table gets the mode the umask gives a new file, not mkstemp's 0600.

        Args:
            tmp_path: Directory the build runs in.
            monkeypatch: Changes into tmp_path.
            umask: The process umask during the write.

        Returns:
            None.

        Raises:
            AssertionError: If the table's mode ignores the umask.
        """
        monkeypatch.chdir(tmp_path)
        previous = os.umask(umask)
        try:
            M.publishMatchTable({"0u1n": ["a.yaml", 0]})
            assert os.umask(umask) == umask
        finally:
            os.umask(previous)

        assert (tmp_path / "MatchTable.yaml").stat().st_mode & 0o777 == 0o666 & ~umask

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
