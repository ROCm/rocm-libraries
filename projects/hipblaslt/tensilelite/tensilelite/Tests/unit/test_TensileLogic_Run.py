# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Unit tests for tensilelite/logic/run.py
"""

import sys

import pytest
import tempfile
import yaml
from pathlib import Path
from unittest.mock import Mock, patch

from tensilelite.logic.run import _setup, Check


@pytest.mark.unit
class TestSetup:
    """Test _setup function"""

    @pytest.mark.parametrize("requested, expected", [(0, 12), (-1, 12), (4, 4)])
    def test_setup_jobs_zero_means_the_cpu_budget(self, requested, expected, tmp_path):
        """--jobs below 1 resolves to the CPU budget; a positive value is kept"""
        logic_file = tmp_path / "logic.yaml"
        logic_file.write_text("dummy")
        args = Mock(Verbose=1, Jobs=requested, CxxCompiler="/usr/bin/g++", CheckAll=True,
                    CheckOnlyCustomKernels=False, Architecture="all", KnownBugs=None,
                    LogicPath=str(logic_file))
        with patch('tensilelite.logic.run.parseArguments', return_value=args), \
             patch('tensilelite.logic.run.validateToolchain', return_value="/usr/bin/g++"), \
             patch('tensilelite.logic.run.makeIsaInfoMap', return_value={}), \
             patch('tensilelite.logic.run.assignGlobalParameters'), \
             patch('tensilelite.logic.run.setVerbosity'), \
             patch('tensilelite.logic.run.CPUThreadCount', return_value=12):
            jobs, *_ = _setup()
        assert jobs == expected

    def test_setup_basic(self):
        """_setup should initialize all components"""
        with patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.makeIsaInfoMap') as mock_make_isa_map, \
             patch('tensilelite.logic.run.assignGlobalParameters') as mock_assign_gp, \
             patch('tensilelite.logic.run.setVerbosity') as mock_set_verbosity, \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args:

            # Mock arguments
            mock_args = Mock()
            mock_args.Verbose = 1
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = True
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = "all"
            mock_args.KnownBugs = None

            with tempfile.TemporaryDirectory() as tmpdir:
                logic_file = Path(tmpdir) / "logic.yaml"
                logic_file.write_text("dummy")
                mock_args.LogicPath = str(logic_file)

                mock_parse_args.return_value = mock_args
                mock_validate_toolchain.return_value = "/usr/bin/g++"
                mock_make_isa_map.return_value = {}

                jobs, isaInfoMap, logicPath, files, check, args = _setup()

                # Verify results
                assert jobs == 4
                assert logicPath == logic_file
                assert len(files) == 1
                assert files[0] == logic_file
                assert check.All is True
                assert check.OnlyCustomKernels is False

                # Verify functions were called
                mock_parse_args.assert_called_once()
                mock_validate_toolchain.assert_called_once_with("/usr/bin/g++")
                mock_make_isa_map.assert_called_once()
                mock_assign_gp.assert_called_once()

    def test_setup_directory_glob(self):
        """_setup should glob for yaml files in directory"""
        with patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.makeIsaInfoMap') as mock_make_isa_map, \
             patch('tensilelite.logic.run.assignGlobalParameters') as mock_assign_gp, \
             patch('tensilelite.logic.run.setVerbosity') as mock_set_verbosity, \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args:

            mock_args = Mock()
            mock_args.Verbose = 1
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = True
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = "all"
            mock_args.LogicFilter = "**/*.yaml"

            with tempfile.TemporaryDirectory() as tmpdir:
                logic_dir = Path(tmpdir)
                (logic_dir / "logic1.yaml").write_text("dummy1")
                (logic_dir / "logic2.yaml").write_text("dummy2")
                (logic_dir / "readme.txt").write_text("not yaml")

                mock_args.LogicPath = str(logic_dir)
                mock_parse_args.return_value = mock_args
                mock_validate_toolchain.return_value = "/usr/bin/g++"
                mock_make_isa_map.return_value = {}

                jobs, isaInfoMap, logicPath, files, check, args = _setup()

                # Should find 2 yaml files
                assert len(files) == 2
                yaml_names = {f.name for f in files}
                assert "logic1.yaml" in yaml_names
                assert "logic2.yaml" in yaml_names

    def test_setup_recursive_yaml_filter_selects_nested_yaml_files_only(self, tmp_path):
        nested = tmp_path / "gfx942" / "Equality"
        nested.mkdir(parents=True)
        selected = nested / "logic.yaml"
        selected.write_text("dummy", encoding="utf-8")
        (nested / "ignore.txt").write_text("not yaml", encoding="utf-8")

        with (
            patch(
                "tensilelite.logic.run.validateToolchain",
                return_value="/usr/bin/g++",
            ),
            patch("tensilelite.logic.run.makeIsaInfoMap", return_value={}),
            patch("tensilelite.logic.run.assignGlobalParameters"),
            patch("tensilelite.logic.run.setVerbosity"),
        ):
            _, _, _, files, _, _ = _setup(
                [str(tmp_path), "--check-all", "--logic-filter", "**/*.yaml"]
            )

        assert files == [selected]

    def test_setup_forwards_explicit_argv(self):
        """Ensure `_setup` parses caller-supplied argv instead of global `sys.argv`."""
        with patch('tensilelite.logic.run.validateToolchain', return_value='/usr/bin/g++'), \
             patch('tensilelite.logic.run.makeIsaInfoMap', return_value={}), \
             patch('tensilelite.logic.run.assignGlobalParameters'), \
             patch('tensilelite.logic.run.setVerbosity'), \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args:
            with tempfile.TemporaryDirectory() as tmpdir:
                logic_file = Path(tmpdir) / 'logic.yaml'
                logic_file.write_text('dummy')
                mock_parse_args.return_value = Mock(
                    Verbose=1,
                    Jobs=1,
                    CxxCompiler='/usr/bin/g++',
                    CheckAll=True,
                    CheckOnlyCustomKernels=False,
                    Architecture='all',
                    LogicPath=str(logic_file),
                )

                _setup(['--check-all', str(logic_file)])

            mock_parse_args.assert_called_once_with(['--check-all', str(logic_file)])

    def test_setup_exits_with_no_checks(self):
        """_setup should exit if no checks specified"""
        with patch('tensilelite.logic.run.parseArguments') as mock_parse_args, \
             patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.setVerbosity') as mock_set_verbosity:

            mock_args = Mock()
            mock_args.Verbose = 1
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = False
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = "all"
            mock_args.LogicPath = "/tmp"

            mock_parse_args.return_value = mock_args
            mock_validate_toolchain.return_value = "/usr/bin/g++"

            with pytest.raises(SystemExit) as exc_info:
                _setup()

            assert exc_info.value.code == 0

    def test_setup_exits_with_no_files(self):
        """_setup should exit if no files found"""
        with patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args, \
             patch('tensilelite.logic.run.setVerbosity') as mock_set_verbosity:

            mock_args = Mock()
            mock_args.Verbose = 1
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = True
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = "all"
            mock_args.LogicFilter = "**/*.yaml"

            with tempfile.TemporaryDirectory() as tmpdir:
                empty_dir = Path(tmpdir)
                mock_args.LogicPath = str(empty_dir)

                mock_parse_args.return_value = mock_args
                mock_validate_toolchain.return_value = "/usr/bin/g++"

                with pytest.raises(SystemExit) as exc_info:
                    _setup()

                assert exc_info.value.code == 1

    def test_setup_verbose_mode(self):
        """_setup should handle verbose mode correctly"""
        with patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.makeIsaInfoMap') as mock_make_isa_map, \
             patch('tensilelite.logic.run.assignGlobalParameters') as mock_assign_gp, \
             patch('tensilelite.logic.run.setVerbosity') as mock_set_verbosity, \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args:

            mock_args = Mock()
            mock_args.Verbose = 2  # High verbosity
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = True
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = "all"

            with tempfile.TemporaryDirectory() as tmpdir:
                logic_file = Path(tmpdir) / "logic.yaml"
                logic_file.write_text("dummy")
                mock_args.LogicPath = str(logic_file)

                mock_parse_args.return_value = mock_args
                mock_validate_toolchain.return_value = "/usr/bin/g++"
                mock_make_isa_map.return_value = {}

                jobs, isaInfoMap, logicPath, files, check, args = _setup()

                # In verbose mode (>= 2), setVerbosity is called only once at the start
                assert mock_set_verbosity.call_count == 1
                mock_set_verbosity.assert_called_with(2)

                # Verify PrintSolutionRejectionReason is set in verbose mode
                assert mock_assign_gp.called
                gp_config = mock_assign_gp.call_args[0][0]
                assert "PrintSolutionRejectionReason" in gp_config
                assert gp_config["PrintSolutionRejectionReason"] is True

    def test_setup_non_verbose_mode(self):
        """_setup should not set PrintSolutionRejectionReason in non-verbose mode"""
        with patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.makeIsaInfoMap') as mock_make_isa_map, \
             patch('tensilelite.logic.run.assignGlobalParameters') as mock_assign_gp, \
             patch('tensilelite.logic.run.setVerbosity') as mock_set_verbosity, \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args:

            mock_args = Mock()
            mock_args.Verbose = 0  # Not verbose
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = True
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = "all"

            with tempfile.TemporaryDirectory() as tmpdir:
                logic_file = Path(tmpdir) / "logic.yaml"
                logic_file.write_text("dummy")
                mock_args.LogicPath = str(logic_file)

                mock_parse_args.return_value = mock_args
                mock_validate_toolchain.return_value = "/usr/bin/g++"
                mock_make_isa_map.return_value = {}

                jobs, isaInfoMap, logicPath, files, check, args = _setup()

                # In non-verbose mode (< 2), setVerbosity is called 3 times:
                # 1. Initial setVerbosity(0)
                # 2. setVerbosity(0) before makeIsaInfoMap
                # 3. setVerbosity(0) after assignGlobalParameters
                assert mock_set_verbosity.call_count == 3

                # In non-verbose mode, gp_config should be empty
                gp_config = mock_assign_gp.call_args[0][0]
                assert gp_config == {}

    def test_setup_with_single_file(self):
        """_setup should handle single file path correctly"""
        with patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.makeIsaInfoMap') as mock_make_isa_map, \
             patch('tensilelite.logic.run.assignGlobalParameters') as mock_assign_gp, \
             patch('tensilelite.logic.run.setVerbosity') as mock_set_verbosity, \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args:

            mock_args = Mock()
            mock_args.Verbose = 1
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = True
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = "all"

            with tempfile.TemporaryDirectory() as tmpdir:
                # Create a single YAML file
                logic_file = Path(tmpdir) / "single_logic.yaml"
                logic_file.write_text("dummy")
                mock_args.LogicPath = str(logic_file)

                mock_parse_args.return_value = mock_args
                mock_validate_toolchain.return_value = "/usr/bin/g++"
                mock_make_isa_map.return_value = {}

                jobs, isaInfoMap, logicPath, files, check, args = _setup()

                # Should return single file in list
                assert len(files) == 1
                assert files[0] == logic_file
                assert logicPath == logic_file

    @staticmethod
    def _write_logic(path, arch):
        """Write a minimal logic YAML whose declared gfx arch (root sequence
        item at index 2) is `arch`, matching what load_logic_gfx_arch reads."""
        path.write_text(f"- MinVersion\n- ProblemType\n- {arch}\n")

    def _run_setup_with_arch(self, files_by_arch, architecture):
        """Drive _setup over a temp dir of logic files with the given
        --architecture value; returns the surviving files."""
        with patch('tensilelite.logic.run.validateToolchain') as mock_validate_toolchain, \
             patch('tensilelite.logic.run.makeIsaInfoMap') as mock_make_isa_map, \
             patch('tensilelite.logic.run.assignGlobalParameters'), \
             patch('tensilelite.logic.run.setVerbosity'), \
             patch('tensilelite.logic.run.parseArguments') as mock_parse_args:

            mock_args = Mock()
            mock_args.Verbose = 1
            mock_args.Jobs = 4
            mock_args.CxxCompiler = "/usr/bin/g++"
            mock_args.CheckAll = True
            mock_args.CheckOnlyCustomKernels = False
            mock_args.Architecture = architecture
            mock_args.LogicFilter = "**/*.yaml"

            with tempfile.TemporaryDirectory() as tmpdir:
                logic_dir = Path(tmpdir)
                for name, arch in files_by_arch:
                    self._write_logic(logic_dir / name, arch)

                mock_args.LogicPath = str(logic_dir)
                mock_parse_args.return_value = mock_args
                mock_validate_toolchain.return_value = "/usr/bin/g++"
                mock_make_isa_map.return_value = {}

                _, _, _, files, _, _ = _setup()
                return {f.name for f in files}

    def test_setup_filters_by_architecture(self):
        """_setup should keep only logic files whose declared arch is requested"""
        survivors = self._run_setup_with_arch(
            [("gfx1151_a.yaml", "gfx1151"),
             ("gfx942_b.yaml", "gfx942"),
             ("gfx950_c.yaml", "gfx950")],
            "gfx1151;gfx942",
        )
        assert survivors == {"gfx1151_a.yaml", "gfx942_b.yaml"}

    def test_setup_architecture_matches_predicated_request(self):
        """A bare header arch matches a predicated request (gfx942 vs gfx942:xnack+)"""
        survivors = self._run_setup_with_arch(
            [("gfx942_b.yaml", "gfx942"), ("gfx1151_a.yaml", "gfx1151")],
            "gfx942:xnack+",
        )
        assert survivors == {"gfx942_b.yaml"}

    def test_setup_all_keeps_every_file(self):
        """--architecture all (the default) keeps every logic file"""
        survivors = self._run_setup_with_arch(
            [("gfx1151_a.yaml", "gfx1151"), ("gfx942_b.yaml", "gfx942")],
            "all",
        )
        assert survivors == {"gfx1151_a.yaml", "gfx942_b.yaml"}

    def test_setup_exits_when_no_files_for_architecture(self):
        """_setup should exit 1 when no logic files match the requested arch"""
        with pytest.raises(SystemExit) as exc_info:
            self._run_setup_with_arch(
                [("gfx1151_a.yaml", "gfx1151")], "gfx900",
            )
        assert exc_info.value.code == 1


@pytest.mark.unit
class TestMain:
    """Test main function"""

    def test_main_loads_bundled_known_bugs_only_when_requested(self):
        """The bundled resource requires the explicit parser sentinel."""
        from tensilelite.logic.parse_arguments import BUNDLED_KNOWN_BUGS
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_bundled_known_bugs') as mock_load_bundled, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_file, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures'), \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2
            mock_args.KnownBugs = BUNDLED_KNOWN_BUGS
            mock_args.Architecture = "all"

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")
                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )
                known_bugs = frozenset({("logic.yaml", 7)})
                mock_load_bundled.return_value = known_bugs
                mock_corpus_check.return_value = []
                mock_parallel_map.return_value = [(5, 5, 0, 0, 0)]

                main()

                mock_load_bundled.assert_called_once_with()
                mock_load_file.assert_not_called()
                assert mock_parallel_map.call_args.args[0].args[3] == known_bugs

    def test_main_basic_execution(self):
        """main should execute full workflow"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            # Mock setup
            mock_args = Mock()
            mock_args.Verbose = 2  # Use Verbose=2 to avoid threading behavior
            mock_args.KnownBugs = None

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4,  # jobs
                    {},  # isaInfoMap
                    Path(tmpdir),  # logicPath
                    [test_file],  # files
                    Check(OnlyCustomKernels=False, All=True),  # check
                    mock_args
                )

                mock_load_bugs.return_value = frozenset()
                mock_corpus_check.return_value = []
                # ParallelMap2 returns list of
                # (keep, total, known_bug_skips, chip_id_failures, stale_known_bugs)
                mock_parallel_map.return_value = [(5, 5, 0, 0, 0)]

                # Should not raise - exits with None
                try:
                    main()
                except SystemExit as e:
                    # Exit code None or 0 means success
                    assert e.code in (None, 0)

                mock_reset.assert_called_once()
                mock_setup.assert_called_once()
                mock_load_bugs.assert_called_once()
                mock_parallel_map.assert_called_once()

    def test_main_forwards_explicit_argv_and_returns_zero(self):
        """Ensure `main` forwards caller-supplied argv and returns zero on success."""
        from tensilelite.logic.run import main

        argv = ["logic", "--check-all"]
        with patch('tensilelite.logic.run.ParallelMap2', return_value=[(1, 1, 0, 0, 0)]), \
             patch('tensilelite.logic.run.load_known_bugs', return_value=frozenset()), \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures'), \
             patch('tensilelite.logic.run.check_corpus_invariants', return_value=[]), \
             patch('warnings.filterwarnings'):
            mock_args = Mock(Verbose=2, KnownBugs=None)
            mock_setup.return_value = (
                1, {}, Path('.'), [Path('logic.yaml')],
                Check(OnlyCustomKernels=False, All=True), mock_args,
            )

            assert main(argv) == 0
            mock_setup.assert_called_once_with(argv)

    def test_main_with_rejects(self):
        """main should exit with code 1 when solutions are rejected"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2  # Use Verbose=2 to avoid threading behavior
            mock_args.KnownBugs = None

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )

                mock_load_bugs.return_value = frozenset()
                mock_corpus_check.return_value = []
                # 3 kept out of 5 total = 2 rejects
                mock_parallel_map.return_value = [(3, 5, 0, 0, 0)]

                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 1

    def test_main_with_chip_id_failures(self):
        """main should exit with code 1 when chip ID failures occur"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2  # Use Verbose=2 to avoid threading behavior
            mock_args.KnownBugs = None

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )

                mock_load_bugs.return_value = frozenset()
                mock_corpus_check.return_value = []
                # keep=5, total=5, known_bug_skips=0, chip_id_failures=1, stale_known_bugs=0
                mock_parallel_map.return_value = [(5, 5, 0, 1, 0)]

                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 1

    def test_main_handles_known_bugs_error(self):
        """main should exit with code 1 on known bugs loading error"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2  # Use Verbose=2 to avoid threading behavior
            mock_args.KnownBugs = "invalid.yaml"

            mock_setup.return_value = (
                4, {}, Path("/tmp"), [],
                Check(OnlyCustomKernels=False, All=True),
                mock_args
            )

            mock_corpus_check.return_value = []
            mock_load_bugs.side_effect = ValueError("Invalid YAML")

            with pytest.raises(SystemExit) as exc_info:
                main()

            assert exc_info.value.code == 1

    def test_main_fails_fast_on_corpus_violations_without_running_the_loop(self):
        """main should exit 1 immediately on corpus-invariant violations,
        without loading known-bugs or running the (expensive) per-solution
        ParallelMap2 loop -- these are unconditional hard failures with no
        known-bugs escape hatch (see logic.valid_corpus_consistency's docstring)."""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2
            mock_args.KnownBugs = None

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )

                mock_corpus_check.return_value = ["some corpus violation"]

                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 1
                mock_load_bugs.assert_not_called()
                mock_parallel_map.assert_not_called()

    def test_main_aggregates_multiple_batches(self):
        """main should aggregate results from multiple batches"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2  # Use Verbose=2 to avoid threading behavior
            mock_args.KnownBugs = None

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )

                mock_load_bugs.return_value = frozenset()
                mock_corpus_check.return_value = []
                # Multiple batch results
                # (keep, total, known_bug_skips, chip_id_failures, stale_known_bugs)
                mock_parallel_map.return_value = [
                    (5, 5, 1, 0, 0),  # Batch 1
                    (3, 5, 0, 1, 0),  # Batch 2
                    (4, 4, 0, 0, 0),  # Batch 3
                ]

                # Total: 12 keep, 14 total, 1 known_bug_skip, 1 chip_id_failure
                # Rejects: 2, should exit with code 1
                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 1

    def test_main_verbose_mode_no_progress(self):
        """main should not show progress in verbose mode"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'), \
             patch('threading.Thread') as mock_thread:

            mock_args = Mock()
            mock_args.Verbose = 2  # Verbose mode
            mock_args.KnownBugs = None

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )

                mock_load_bugs.return_value = frozenset()
                mock_corpus_check.return_value = []
                mock_parallel_map.return_value = [(5, 5, 0, 0, 0)]

                try:
                    main()
                except SystemExit:
                    pass

                # Progress thread should not be created in verbose mode
                mock_thread.assert_not_called()

    def test_main_strict_known_bugs_exits_on_stale(self):
        """main should exit 1 under --strict-known-bugs when a stale entry now passes"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2  # Use Verbose=2 to avoid threading behavior
            mock_args.KnownBugs = None
            mock_args.StrictKnownBugs = True

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )

                mock_load_bugs.return_value = frozenset()
                mock_corpus_check.return_value = []
                # No rejects, no chip-id failures, but 2 stale known-bug entries
                # now pass validation -> strict mode must fail.
                mock_parallel_map.return_value = [(5, 5, 0, 0, 2)]

                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 1

    def test_main_stale_known_bugs_lenient_without_strict(self):
        """main should not fail on stale entries when --strict-known-bugs is off"""
        from tensilelite.logic.run import main

        with patch('tensilelite.logic.run.ParallelMap2') as mock_parallel_map, \
             patch('tensilelite.logic.run.load_known_bugs') as mock_load_bugs, \
             patch('tensilelite.logic.run._setup') as mock_setup, \
             patch('tensilelite.logic.run.reset_reported_failures') as mock_reset, \
             patch('tensilelite.logic.run.check_corpus_invariants') as mock_corpus_check, \
             patch('warnings.filterwarnings'):

            mock_args = Mock()
            mock_args.Verbose = 2  # Use Verbose=2 to avoid threading behavior
            mock_args.KnownBugs = None
            mock_args.StrictKnownBugs = False

            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "logic.yaml"
                test_file.write_text("dummy")

                mock_setup.return_value = (
                    4, {}, Path(tmpdir), [test_file],
                    Check(OnlyCustomKernels=False, All=True),
                    mock_args
                )

                mock_load_bugs.return_value = frozenset()
                mock_corpus_check.return_value = []
                # Stale entries present but strict mode off -> warn only, success.
                mock_parallel_map.return_value = [(5, 5, 0, 0, 2)]

                # Should not raise - exits with None (or 0)
                try:
                    main()
                except SystemExit as e:
                    assert e.code in (None, 0)


GENERATOR_LOGIC = (
    Path(__file__).parent
    / "test_data"
    / "skinny_gemm_logic"
    / "gfx950_Cijk_Alik_Bljk_F8BS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_SAB_SAV_UserArgs_SkinnyGEMM.yaml"
)


@pytest.mark.unit
class TestGeneratorKernels:
    """TensileLogic accepts generator custom kernels without the code generation module."""

    @staticmethod
    def runChecks(logicDir, check):
        from tensilelite.logic.run import _runChecks

        return _runChecks(logicDir, {}, check, frozenset(), sorted(logicDir.glob("*.yaml")))

    @staticmethod
    def writeLogic(tmp_path, edit=None):
        data = yaml.safe_load(GENERATOR_LOGIC.read_text())
        if edit is not None:
            edit(data["Solutions"])
        (tmp_path / GENERATOR_LOGIC.name).write_text(yaml.safe_dump(data))
        return tmp_path

    @pytest.mark.parametrize("check", [Check(OnlyCustomKernels=False, All=True), Check(OnlyCustomKernels=True, All=False)])
    def test_fixture_solutions_are_kept(self, check):
        keep, total, *_ = self.runChecks(GENERATOR_LOGIC.parent, check)
        assert (keep, total) == (10, 10)

    def test_invalid_params_are_reported_and_not_kept(self, tmp_path, capsys):
        def breakSecondSolution(solutions):
            solutions[1]["CustomKernel"]["generatorParams"]["upIters"] = -1

        logicDir = self.writeLogic(tmp_path, breakSecondSolution)
        keep, total, *_ = self.runChecks(logicDir, Check(OnlyCustomKernels=False, All=True))
        assert (keep, total) == (9, 10)
        output = capsys.readouterr().out
        assert "Error: Validation failed: the SkinnyGEMM generatorParams upIters must not be negative" in output
        assert "index: 1" in output

    def test_missing_param_and_unknown_generator_are_not_kept(self, tmp_path, capsys):
        def breakSolutions(solutions):
            del solutions[0]["CustomKernel"]["generatorParams"]["tn"]
            solutions[2]["CustomKernel"]["generator"] = "Nope"

        logicDir = self.writeLogic(tmp_path, breakSolutions)
        keep, total, *_ = self.runChecks(logicDir, Check(OnlyCustomKernels=False, All=True))
        assert (keep, total) == (8, 10)
        output = capsys.readouterr().out
        assert "missing tn" in output
        assert "unknown kernel generator" in output

    def test_validation_does_not_import_the_codegen_module(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "tensilelite_codegen", None)
        keep, total, *_ = self.runChecks(GENERATOR_LOGIC.parent, Check(OnlyCustomKernels=False, All=True))
        assert (keep, total) == (10, 10)
