################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################

"""Test STINKY_TOTAL_INST_BYTES verification and reader selection."""

import subprocess
from pathlib import Path

import pytest

import tensilelite_verify_stinky_elf_text as verify_stinky
from tensilelite import verify_stinky_comment_vs_elf_text as generator_verifier

pytestmark = pytest.mark.unit


def _unexpected_lookup():
    pytest.fail("readelf search paths were requested before an ELF read was needed")


class TestExtractStinkyTotalInstBytes:
    """Test the stinky marker extraction from asm text."""

    def test_extract_valid_marker(self):
        s_text = "# some assembly\n# STINKY_TOTAL_INST_BYTES: 1024\n.text"
        cost = verify_stinky.extract_stinky_total_inst_bytes(s_text)
        assert cost == 1024

    def test_extract_marker_no_newline(self):
        s_text = "# STINKY_TOTAL_INST_BYTES: 512"
        cost = verify_stinky.extract_stinky_total_inst_bytes(s_text)
        assert cost == 512

    def test_extract_marker_missing_returns_none(self):
        s_text = "# just some assembly\n.text"
        cost = verify_stinky.extract_stinky_total_inst_bytes(s_text)
        assert cost is None

    def test_extract_marker_empty_string_returns_none(self):
        cost = verify_stinky.extract_stinky_total_inst_bytes("")
        assert cost is None

    def test_extract_marker_whitespace_variations(self):
        # Test various whitespace patterns
        s_text = "# STINKY_TOTAL_INST_BYTES:   256"
        cost = verify_stinky.extract_stinky_total_inst_bytes(s_text)
        assert cost == 256


class TestParseDotTextSize:
    """Test the .text section size extraction from readelf output."""

    def test_parse_text_size_hex(self):
        readelf_out = """Section Headers:
  [Nr] Name          Type            Address          Offset
  [ 1] .text         PROGBITS        0000000000000000  00000000  0001000  00000"""
        size = verify_stinky._parse_dot_text_size(readelf_out)
        assert size == 0x1000

    def test_parse_text_size_hex_with_0x_prefix(self):
        readelf_out = ".text PROGBITS 0x1000 0x2000 0x800 AX"
        size = verify_stinky._parse_dot_text_size(readelf_out)
        assert size == 0x800

    def test_parse_text_size_no_prefix(self):
        readelf_out = "  [ 1] .text         PROGBITS        0x0000000000000000  0x0000000000000000  9660  00"
        size = verify_stinky._parse_dot_text_size(readelf_out)
        assert size == 0x9660

    def test_parse_text_size_not_found_returns_none(self):
        readelf_out = """Section Headers:
  [Nr] Name
  [ 1] .rodata
  [ 2] .data"""
        size = verify_stinky._parse_dot_text_size(readelf_out)
        assert size is None

    def test_parse_text_size_empty_input_returns_none(self):
        size = verify_stinky._parse_dot_text_size("")
        assert size is None

    def test_parse_text_size_insufficient_tokens(self):
        readelf_out = ".text PROGBITS"
        size = verify_stinky._parse_dot_text_size(readelf_out)
        assert size is None


class TestFindReadelf:
    """Test readelf executable location."""

    def test_find_readelf_in_selected_executable_path(self, tmp_path):
        readelf = tmp_path / "llvm-readelf"
        readelf.write_text("#!/bin/sh\necho fake")
        readelf.chmod(0o755)

        assert verify_stinky._find_readelf([tmp_path]) == readelf

    def test_find_readelf_uses_selected_path_order(self, tmp_path):
        first = tmp_path / "first"
        second = tmp_path / "second"
        first.mkdir()
        second.mkdir()
        readelf = second / "llvm-readelf"
        readelf.write_text("#!/bin/sh\necho rocm")
        readelf.chmod(0o755)
        assert verify_stinky._find_readelf([first, second]) == readelf
        first_readelf = first / "readelf"
        first_readelf.touch()
        first_readelf.chmod(0o755)
        assert verify_stinky._find_readelf([first, second]) == first_readelf

    def test_find_readelf_not_found_returns_none(self, tmp_path):
        assert verify_stinky._find_readelf([tmp_path]) is None


class TestReadelfSectionHeaders:
    """Test readelf invocation."""

    @pytest.mark.parametrize(
        "error", [OSError("cannot launch"), subprocess.TimeoutExpired("readelf", 120)]
    )
    def test_reader_process_error_is_reported(self, tmp_path, monkeypatch, error):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# STINKY_TOTAL_INST_BYTES: 100\n")
        o_path = tmp_path / "kernel.o"
        o_path.touch()
        readelf = tmp_path / "readelf"
        readelf.touch()
        readelf.chmod(0o755)

        def fail(*args, **kwargs):
            raise error

        monkeypatch.setattr(verify_stinky.subprocess, "run", fail)
        rc, _, err = verify_stinky.verify_stinky_paths(
            s_path, o_path, search_paths=lambda: [tmp_path]
        )
        assert rc == 2
        assert str(error) in err

    def test_generator_retries_with_same_reader(self, tmp_path, monkeypatch):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# STINKY_TOTAL_INST_BYTES: 16\n")
        o_path = tmp_path / "kernel.o"
        o_path.touch()
        readelf = tmp_path / "llvm-readelf"
        readelf.touch()
        readelf.chmod(0o755)
        monkeypatch.setattr(generator_verifier, "executable_search_paths", lambda: [tmp_path])
        commands = []

        def run(argv, **kwargs):
            commands.append(argv)
            if "-W" in argv:
                return subprocess.CompletedProcess(argv, 1, "", "unsupported option")
            return subprocess.CompletedProcess(argv, 0, ".text PROGBITS 0 0 10 AX", "")

        monkeypatch.setattr(verify_stinky.subprocess, "run", run)
        rc, out, err = generator_verifier.verify_stinky_paths(s_path, o_path)
        assert rc == 0
        assert "OK STINKY_TOTAL_INST_BYTES=16" in out
        assert not err
        assert commands == [
            [str(readelf), "-W", "-S", str(o_path)],
            [str(readelf), "-S", str(o_path)],
        ]


class TestVerifyStinkyPaths:
    """Test the main verification logic with synthetic fixtures."""

    def test_verify_missing_s_file(self, tmp_path):
        s_path = tmp_path / "missing.s"
        o_path = tmp_path / "kernel.o"
        o_path.write_bytes(b"")
        rc, out, err = verify_stinky.verify_stinky_paths(
            s_path, o_path, search_paths=_unexpected_lookup
        )
        assert rc == 2
        assert "missing file" in err

    def test_verify_missing_o_file(self, tmp_path):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# STINKY_TOTAL_INST_BYTES: 100\n")
        o_path = tmp_path / "missing.o"
        rc, out, err = verify_stinky.verify_stinky_paths(
            s_path, o_path, search_paths=_unexpected_lookup
        )
        assert rc == 2
        assert "missing file" in err

    def test_verify_no_stinky_marker_skip(self, tmp_path):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# just assembly\n.section .text\n")
        o_path = tmp_path / "kernel.o"
        o_path.write_bytes(b"")
        rc, out, err = verify_stinky.verify_stinky_paths(
            s_path, o_path, search_paths=_unexpected_lookup
        )
        assert rc == 0
        assert "skip" in out.lower()

    def test_verify_s_file_read_error(self, tmp_path, monkeypatch):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# STINKY_TOTAL_INST_BYTES: 100\n")
        o_path = tmp_path / "kernel.o"
        o_path.write_bytes(b"")
        # Mock read_text to raise OSError
        original_read = Path.read_text

        def mock_read(self, *args, **kwargs):
            if "kernel.s" in str(self):
                raise OSError("Permission denied")
            return original_read(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", mock_read)
        rc, out, err = verify_stinky.verify_stinky_paths(
            s_path, o_path, search_paths=_unexpected_lookup
        )
        assert rc == 2
        assert "read" in err

    def test_generator_does_not_fall_back_to_host_path(self, tmp_path, monkeypatch):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# STINKY_TOTAL_INST_BYTES: 100\n")
        o_path = tmp_path / "kernel.o"
        o_path.write_bytes(b"")
        readelf = tmp_path / "readelf"
        readelf.touch()
        readelf.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setattr(generator_verifier, "executable_search_paths", lambda: [tmp_path / "rocm"])
        rc, out, err = generator_verifier.verify_stinky_paths(s_path, o_path)
        assert rc == 2
        assert "readelf" in err.lower()

    def test_verify_readelf_no_text_section(self, tmp_path, monkeypatch):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# STINKY_TOTAL_INST_BYTES: 100\n")
        o_path = tmp_path / "kernel.o"
        o_path.write_bytes(b"")
        # Mock _readelf_section_headers to return valid but text-free output
        readelf = tmp_path / "readelf"
        readelf.touch()
        readelf.chmod(0o755)
        monkeypatch.setattr(
            verify_stinky,
            "_readelf_section_headers",
            lambda path, exe: (0, "Section Headers:\n[.rodata]", ""),
        )
        rc, out, err = verify_stinky.verify_stinky_paths(
            s_path, o_path, search_paths=lambda: [tmp_path]
        )
        assert rc == 2
        assert "could not find .text" in err


class TestMain:
    """Test the CLI entry point."""

    def test_main_with_missing_args(self):
        with pytest.raises(SystemExit):
            verify_stinky.main([])

    def test_main_cli_help(self, capsys):
        with pytest.raises(SystemExit):
            verify_stinky.main(["--help"])
        assert "Compare STINKY_TOTAL_INST_BYTES" in capsys.readouterr().out

    def test_main_skip_no_stinky_marker(self, tmp_path, capsys):
        s_path = tmp_path / "kernel.s"
        s_path.write_text("# just assembly\n")
        o_path = tmp_path / "kernel.o"
        o_path.write_bytes(b"")
        rc = verify_stinky.main([str(s_path), str(o_path)])
        assert rc == 0
        assert "skip" in capsys.readouterr().out.lower()

    def test_main_missing_file_error(self, tmp_path, capsys):
        s_path = tmp_path / "missing.s"
        o_path = tmp_path / "missing.o"
        rc = verify_stinky.main([str(s_path), str(o_path)])
        assert rc == 2
        captured = capsys.readouterr()
        assert "missing file" in captured.err
