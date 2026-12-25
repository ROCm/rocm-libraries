#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for check_plugin_exports.py.

Most cases write canned `nm -D --defined-only` output to a file and pass it
through `--nm-output`, so no toolchain, build or GPU is needed; the nm error
cases run a missing executable and the Python interpreter as nm:

    python3 dnn-providers/miopen-provider/cmake/test_check_plugin_exports.py -v
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_plugin_exports  # noqa: E402

# The entry points the plugin exports, as `nm -D --defined-only` lists them.
HIPDNN_ENTRY_POINTS = [
    "hipdnnPluginGetApiVersion",
    "hipdnnPluginGetLastErrorString",
    "hipdnnPluginGetName",
    "hipdnnPluginGetType",
    "hipdnnPluginGetVersion",
    "hipdnnPluginSetLogLevel",
    "hipdnnPluginSetLoggingCallback",
    "hipdnnEnginePluginCreate",
    "hipdnnEnginePluginCreateExecutionContext",
    "hipdnnEnginePluginDestroy",
    "hipdnnEnginePluginDestroyEngineDetails",
    "hipdnnEnginePluginDestroyExecutionContext",
    "hipdnnEnginePluginEnumerateCandidates",
    "hipdnnEnginePluginExecuteOpGraph",
    "hipdnnEnginePluginExecuteOpGraphWithOverrides",
    "hipdnnEnginePluginGetAllEngineIds",
    "hipdnnEnginePluginGetApplicableEngineIds",
    "hipdnnEnginePluginGetEngineDetails",
    "hipdnnEnginePluginGetEngineName",
    "hipdnnEnginePluginGetPrediction",
    "hipdnnEnginePluginGetWorkspaceSize",
    "hipdnnEnginePluginGetWorkspaceSizeFromExecutionContext",
    "hipdnnEnginePluginSetStream",
]

# The entry points hipDNN's backend cannot load an engine plugin without
# (PluginBase::resolveSymbols in projects/hipdnn/backend/src/plugin/PluginCore.cpp,
# EnginePlugin::resolveSymbols in projects/hipdnn/backend/src/plugin/EnginePlugin.cpp).
# Kept apart from the checker's own list so that a change to either shows here.
REQUIRED_ENTRY_POINTS = [
    "hipdnnPluginGetName",
    "hipdnnPluginGetVersion",
    "hipdnnPluginGetType",
    "hipdnnPluginGetLastErrorString",
    "hipdnnEnginePluginGetAllEngineIds",
    "hipdnnEnginePluginCreate",
    "hipdnnEnginePluginDestroy",
    "hipdnnEnginePluginSetStream",
    "hipdnnEnginePluginGetApplicableEngineIds",
    "hipdnnEnginePluginGetEngineDetails",
    "hipdnnEnginePluginDestroyEngineDetails",
    "hipdnnEnginePluginGetWorkspaceSize",
    "hipdnnEnginePluginCreateExecutionContext",
    "hipdnnEnginePluginDestroyExecutionContext",
    "hipdnnEnginePluginGetWorkspaceSizeFromExecutionContext",
    "hipdnnEnginePluginExecuteOpGraph",
]

# Exports of the kinds an object-linked plugin leaks: a weak C++ standard
# library instantiation, a weak typeinfo object and a unique inline static.
WEAK_SYMBOL = "_ZNSt19bad_optional_accessD0Ev"
WEAK_OBJECT = "_ZTISt19bad_optional_access"
UNIQUE_SYMBOL = "_ZZNSt8__detail18__to_chars_10_implIjEEvPcjT_E8__digits"
NON_HIPDNN_SYMBOL = "notAHipdnnSymbol"
HIP_SYMBOL = "hipMalloc"
EXTRA_HIPDNN_SYMBOL = "hipdnnPluginInternalHelper"

PASS_LINE = "plugin exports check: PASS"
REJECT_LINE = "plugin exports check: REJECT"
ERROR_LINE = "plugin exports check: ERROR"
EXIT_PASS = 0
EXIT_REJECT = 1
EXIT_ERROR = 2

# The PASS_REGULAR_EXPRESSION of the CTest entry
# miopen-provider-plugin-export-check-rejects-unscripted-plugin
# (dnn-providers/miopen-provider/CMakeLists.txt). It matches only the
# unexpected-exports rejection line; a change to that line must change both.
CTEST_LEAKED_EXPORTS_REGEX = (
    "plugin exports check: REJECT: .+ exports [0-9]+ symbols other than "
)


def nm_line(index: int, symbol_type: str, name: str) -> str:
    """One `<address> <type> <name>` line of `nm -D --defined-only`."""
    return f"{0x12340 + 0x10 * index:016x} {symbol_type} {name}"


def entry_point_lines(names: list[str]) -> list[str]:
    return [nm_line(index, "T", name) for index, name in enumerate(names)]


def with_extra(symbol_type: str, name: str) -> list[str]:
    """The plugin's entry points plus one more symbol."""
    return entry_point_lines(HIPDNN_ENTRY_POINTS) + [
        nm_line(len(HIPDNN_ENTRY_POINTS), symbol_type, name)
    ]


class TestCheckPluginExports(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def run_main(self, argv: list[str]) -> tuple[int, str]:
        """Runs main() with the given arguments; returns its exit code and output."""
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            try:
                code = check_plugin_exports.main(argv)
            except SystemExit as error:
                code = error.code
        return code, captured.getvalue()

    def run_check(self, lines: list[str]) -> tuple[int, str]:
        """Runs main() on the given nm lines; returns its exit code and output."""
        nm_output = self.directory / "nm.txt"
        nm_output.write_text(
            "".join(line + "\n" for line in lines), encoding="utf-8", newline="\n"
        )
        return self.run_main(["--nm-output", str(nm_output), "libmiopen_plugin.so"])

    def assert_passed(self, result: tuple[int, str]) -> None:
        code, output = result
        self.assertEqual(code, EXIT_PASS, output)
        self.assertIn(PASS_LINE, output)
        self.assertNotIn(REJECT_LINE, output)
        self.assertNotIn(ERROR_LINE, output)

    def assert_rejected(self, result: tuple[int, str], offending: str = "") -> None:
        code, output = result
        self.assertEqual(code, EXIT_REJECT, output)
        self.assertIn(REJECT_LINE, output)
        self.assertNotIn(ERROR_LINE, output)
        self.assertNotIn(PASS_LINE, output)
        if offending:
            self.assertIn(offending, output)

    def assert_error(self, result: tuple[int, str], detail: str = "") -> None:
        code, output = result
        self.assertEqual(code, EXIT_ERROR, output)
        self.assertIn(ERROR_LINE, output)
        self.assertNotIn(REJECT_LINE, output)
        self.assertNotIn(PASS_LINE, output)
        if detail:
            self.assertIn(detail, output)

    # Policy: what passes.

    def test_accepts_only_hipdnn_text_symbols(self) -> None:
        self.assert_passed(self.run_check(entry_point_lines(HIPDNN_ENTRY_POINTS)))

    def test_accepts_required_entry_points_only(self) -> None:
        # The optional entry points may be absent.
        self.assert_passed(self.run_check(entry_point_lines(REQUIRED_ENTRY_POINTS)))

    def test_accepts_extra_hipdnn_text_symbol(self) -> None:
        self.assert_passed(self.run_check(with_extra("T", EXTRA_HIPDNN_SYMBOL)))

    def test_accepts_versioned_names(self) -> None:
        lines = [
            nm_line(index, "T", f"{name}@@PLUGIN_1.0")
            for index, name in enumerate(HIPDNN_ENTRY_POINTS)
        ]
        self.assert_passed(self.run_check(lines))

    def test_accepts_single_at_versioned_names(self) -> None:
        lines = [
            nm_line(index, "T", f"{name}@PLUGIN_1.0")
            for index, name in enumerate(HIPDNN_ENTRY_POINTS)
        ]
        self.assert_passed(self.run_check(lines))

    def test_accepts_lines_without_address(self) -> None:
        self.assert_passed(
            self.run_check([f"T {name}" for name in HIPDNN_ENTRY_POINTS])
        )

    def test_checker_requires_exactly_the_backend_entry_points(self) -> None:
        self.assertEqual(
            sorted(check_plugin_exports.REQUIRED_SYMBOLS), sorted(REQUIRED_ENTRY_POINTS)
        )

    # Policy: what is rejected.

    def test_rejects_weak_symbol(self) -> None:
        self.assert_rejected(self.run_check(with_extra("W", WEAK_SYMBOL)), WEAK_SYMBOL)

    def test_rejects_weak_object(self) -> None:
        self.assert_rejected(self.run_check(with_extra("V", WEAK_OBJECT)), WEAK_OBJECT)

    def test_rejects_unique_symbol(self) -> None:
        self.assert_rejected(
            self.run_check(with_extra("u", UNIQUE_SYMBOL)), UNIQUE_SYMBOL
        )

    def test_rejects_weak_hipdnn_symbol(self) -> None:
        # The type rule rejects it; the name rule alone would accept it.
        self.assert_rejected(
            self.run_check(with_extra("W", EXTRA_HIPDNN_SYMBOL)), EXTRA_HIPDNN_SYMBOL
        )

    def test_rejects_local_text_hipdnn_symbol(self) -> None:
        self.assert_rejected(
            self.run_check(with_extra("t", EXTRA_HIPDNN_SYMBOL)), EXTRA_HIPDNN_SYMBOL
        )

    def test_rejects_text_symbol_without_hipdnn_prefix(self) -> None:
        self.assert_rejected(
            self.run_check(with_extra("T", NON_HIPDNN_SYMBOL)), NON_HIPDNN_SYMBOL
        )

    def test_rejects_text_symbol_containing_hipdnn(self) -> None:
        # A C++ name in namespace hipdnn contains the prefix but does not start with it.
        mangled = "_ZN6hipdnn3fooEv"
        self.assert_rejected(self.run_check(with_extra("T", mangled)), mangled)

    def test_rejects_versioned_non_hipdnn_symbol(self) -> None:
        for suffix in ("@@PLUGIN_1.0", "@PLUGIN_1.0"):
            with self.subTest(suffix=suffix):
                code, output = self.run_check(
                    with_extra("T", f"{NON_HIPDNN_SYMBOL}{suffix}")
                )
                self.assert_rejected((code, output))
                # The listing shows the name without its version.
                self.assertIn(f"  T {NON_HIPDNN_SYMBOL}\n", output)

    def test_ctest_regex_matches_only_leaked_exports_line(self) -> None:
        code, output = self.run_check(with_extra("W", WEAK_SYMBOL))
        self.assert_rejected((code, output), WEAK_SYMBOL)
        self.assertIn(
            f"{REJECT_LINE}: libmiopen_plugin.so exports 1 symbols other than "
            "hipdnn* text symbols:\n",
            output,
        )
        self.assertRegex(output, CTEST_LEAKED_EXPORTS_REGEX)
        # A rejection for a missing entry point alone does not pass the CTest entry.
        names = [name for name in HIPDNN_ENTRY_POINTS if name != "hipdnnPluginGetName"]
        code, output = self.run_check(entry_point_lines(names))
        self.assert_rejected((code, output), "hipdnnPluginGetName")
        self.assertNotRegex(output, CTEST_LEAKED_EXPORTS_REGEX)

    def test_rejects_hip_text_symbol(self) -> None:
        # `hip` is not the export prefix; `hipdnn` is.
        self.assert_rejected(self.run_check(with_extra("T", HIP_SYMBOL)), HIP_SYMBOL)

    def test_rejects_lone_non_hipdnn_symbol(self) -> None:
        self.assert_rejected(
            self.run_check([nm_line(0, "T", NON_HIPDNN_SYMBOL)]), NON_HIPDNN_SYMBOL
        )

    def test_rejects_each_missing_required_entry_point(self) -> None:
        for missing in REQUIRED_ENTRY_POINTS:
            with self.subTest(missing=missing):
                names = [name for name in HIPDNN_ENTRY_POINTS if name != missing]
                self.assert_rejected(self.run_check(entry_point_lines(names)), missing)

    def test_rejects_required_entry_point_exported_as_weak(self) -> None:
        lines = [
            nm_line(index, "W" if name == "hipdnnPluginGetName" else "T", name)
            for index, name in enumerate(HIPDNN_ENTRY_POINTS)
        ]
        self.assert_rejected(self.run_check(lines), "hipdnnPluginGetName")

    def test_rejects_plugin_linked_without_export_list(self) -> None:
        # The shape of the stand-in plugin's table: every entry point plus the
        # weak standard library instantiations and typeinfo objects it defines.
        lines = entry_point_lines(HIPDNN_ENTRY_POINTS)
        lines += [
            nm_line(len(lines), "W", WEAK_SYMBOL),
            nm_line(len(lines) + 1, "W", "_ZNKSt19bad_optional_access4whatEv"),
            nm_line(len(lines) + 2, "V", WEAK_OBJECT),
            nm_line(len(lines) + 3, "V", "_ZSt19piecewise_construct"),
        ]
        self.assert_rejected(self.run_check(lines), WEAK_OBJECT)

    # Script and tool errors: neither a pass nor a rejection.

    def test_errors_on_empty_output(self) -> None:
        # A stripped plugin or a failed nm run lists nothing.
        self.assert_error(self.run_check([]), "no defined dynamic symbols")

    def test_errors_on_unparsable_line(self) -> None:
        lines = entry_point_lines(HIPDNN_ENTRY_POINTS) + [
            "0000000000012340 T hipdnnPluginGetName extra"
        ]
        self.assert_error(self.run_check(lines), "unparsable")

    def test_errors_on_unreadable_nm_output(self) -> None:
        missing = self.directory / "missing.txt"
        self.assert_error(
            self.run_main(["--nm-output", str(missing), "libmiopen_plugin.so"]),
            "cannot read",
        )

    def test_errors_on_non_utf8_nm_output(self) -> None:
        nm_output = self.directory / "nm.txt"
        nm_output.write_bytes(b"0000000000012340 T hipdnn\xff\xfe\n")
        self.assert_error(
            self.run_main(["--nm-output", str(nm_output), "libmiopen_plugin.so"]),
            "cannot read",
        )

    def test_errors_when_nm_cannot_run(self) -> None:
        missing_nm = str(self.directory / "no-such-nm")
        self.assert_error(
            self.run_main(["--nm", missing_nm, "libmiopen_plugin.so"]), "cannot run"
        )

    def test_errors_when_nm_exits_nonzero(self) -> None:
        # The interpreter rejects nm's `-D` option and exits non-zero.
        self.assert_error(
            self.run_main(["--nm", sys.executable, "libmiopen_plugin.so"]), "exited"
        )


if __name__ == "__main__":
    unittest.main()
