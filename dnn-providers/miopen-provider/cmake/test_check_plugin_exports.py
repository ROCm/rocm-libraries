#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for check_plugin_exports.py.

Each case writes canned `nm -D --defined-only` output to a file and passes it
through `--nm-output`, so no toolchain, build or GPU is needed:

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
    "hipdnnEnginePluginExecuteOpGraph",
    "hipdnnEnginePluginExecuteOpGraphWithOverrides",
    "hipdnnEnginePluginGetAllEngineIds",
    "hipdnnEnginePluginGetApplicableEngineIds",
    "hipdnnEnginePluginGetEngineDetails",
    "hipdnnEnginePluginGetEngineName",
    "hipdnnEnginePluginGetWorkspaceSize",
    "hipdnnEnginePluginSetStream",
]

# Exports of the kinds an object-linked plugin leaks: a weak C++ standard
# library instantiation, a weak typeinfo object and a unique inline static.
WEAK_SYMBOL = "_ZNSt19bad_optional_accessD0Ev"
WEAK_OBJECT = "_ZTISt19bad_optional_access"
UNIQUE_SYMBOL = "_ZZNSt8__detail18__to_chars_10_implIjEEvPcjT_E8__digits"
NON_HIPDNN_SYMBOL = "notAHipdnnSymbol"

PASS_LINE = "plugin exports check: PASS"
FAIL_LINE = "plugin exports check: FAIL"


def nm_line(index: int, symbol_type: str, name: str) -> str:
    """One `<address> <type> <name>` line of `nm -D --defined-only`."""
    return f"{0x12340 + 0x10 * index:016x} {symbol_type} {name}"


def entry_point_lines(names: list[str]) -> list[str]:
    return [nm_line(index, "T", name) for index, name in enumerate(names)]


class TestCheckPluginExports(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def run_check(self, lines: list[str]) -> tuple[int, str]:
        """Runs main() on the given nm lines; returns its exit code and output."""
        nm_output = self.directory / "nm.txt"
        nm_output.write_text(
            "".join(line + "\n" for line in lines), encoding="utf-8", newline="\n"
        )
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            try:
                code = check_plugin_exports.main(
                    ["--nm-output", str(nm_output), "libmiopen_plugin.so"]
                )
            except SystemExit as error:
                code = error.code
        return code, captured.getvalue()

    def assert_rejected(self, lines: list[str], offending: str = "") -> None:
        code, output = self.run_check(lines)
        self.assertNotEqual(code, 0, output)
        self.assertIn(FAIL_LINE, output)
        if offending:
            self.assertIn(offending, output)

    def test_accepts_only_hipdnn_text_symbols(self) -> None:
        code, output = self.run_check(entry_point_lines(HIPDNN_ENTRY_POINTS))
        self.assertEqual(code, 0, output)
        self.assertIn(PASS_LINE, output)

    def test_rejects_weak_symbol(self) -> None:
        lines = entry_point_lines(HIPDNN_ENTRY_POINTS) + [
            nm_line(len(HIPDNN_ENTRY_POINTS), "W", WEAK_SYMBOL)
        ]
        self.assert_rejected(lines, WEAK_SYMBOL)

    def test_rejects_weak_object(self) -> None:
        lines = entry_point_lines(HIPDNN_ENTRY_POINTS) + [
            nm_line(len(HIPDNN_ENTRY_POINTS), "V", WEAK_OBJECT)
        ]
        self.assert_rejected(lines, WEAK_OBJECT)

    def test_rejects_unique_symbol(self) -> None:
        lines = entry_point_lines(HIPDNN_ENTRY_POINTS) + [
            nm_line(len(HIPDNN_ENTRY_POINTS), "u", UNIQUE_SYMBOL)
        ]
        self.assert_rejected(lines, UNIQUE_SYMBOL)

    def test_rejects_text_symbol_without_hipdnn_prefix(self) -> None:
        lines = entry_point_lines(HIPDNN_ENTRY_POINTS) + [
            nm_line(len(HIPDNN_ENTRY_POINTS), "T", NON_HIPDNN_SYMBOL)
        ]
        self.assert_rejected(lines, NON_HIPDNN_SYMBOL)

    def test_rejects_empty_output(self) -> None:
        # A stripped plugin or a failed nm run lists nothing; that must not pass.
        self.assert_rejected([])

    def test_rejects_missing_plugin_get_name(self) -> None:
        names = [name for name in HIPDNN_ENTRY_POINTS if name != "hipdnnPluginGetName"]
        self.assert_rejected(entry_point_lines(names), "hipdnnPluginGetName")


if __name__ == "__main__":
    unittest.main()
