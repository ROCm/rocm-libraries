# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Offline regression tests for the hipSPARSE Matrix Market converter."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


class ConverterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "input.mtx"
        self.output = Path(tmp.name) / "output.bin"

    def test_rectangular_non_general(self):
        for symmetry in ("symmetric", "skew-symmetric", "hermitian"):
            # Mirroring would exceed the column or row count, or fit despite the invalid shape.
            for dims, entry in (("2 1", "2 1"), ("2 3", "1 3"), ("2 3", "2 1")):
                with self.subTest(symmetry=symmetry, dims=dims, entry=entry):
                    self.source.write_text(
                        f"%%MatrixMarket matrix coordinate complex {symmetry}\n"
                        f"{dims} 1\n{entry} 3 4\n"
                    )
                    result = subprocess.run(
                        [CONVERTER, self.source, self.output], stderr=subprocess.PIPE
                    )
                    self.assertGreater(result.returncode, 0)
                    self.assertIn(b"Cannot open [read]", result.stderr)
                    self.assertFalse(self.output.exists())

    def test_row_pointer_count_overflow(self):
        self.source.write_text(
            "%%MatrixMarket matrix coordinate pattern general\n2147483647 1 0\n"
        )
        result = subprocess.run([CONVERTER, self.source, self.output], stderr=subprocess.PIPE)
        self.assertGreater(result.returncode, 0)
        self.assertIn(b"Cannot open [read]", result.stderr)
        self.assertFalse(self.output.exists())

    def test_missing_diagonal_hermitian(self):
        self.source.write_text(
            "%%MatrixMarket matrix coordinate complex hermitian\n"
            "3 3 2\n"
            "3 1 3 4\n"
            "2 2 -2 0\n"
        )
        subprocess.run([CONVERTER, self.source, self.output], check=True)

        # The off-diagonal entry and its mirror both have magnitude 5.
        header = (3, 3, 3)
        offsets = (0, 1, 2, 3)
        columns = (2, 1, 0)
        values = (5.0, 2.0, 5.0)
        expected = struct.pack("=3i4i3i3d", *header, *offsets, *columns, *values)
        self.assertEqual(self.output.read_bytes(), expected)


if __name__ == "__main__":
    CONVERTER = sys.argv.pop(1)
    unittest.main()
