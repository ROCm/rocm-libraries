# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""End-to-end checks for matrix preflight and sweep JSON output."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from check_bench_failure import expect_failure


class SweepTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.matrix = Path(directory.name).resolve() / "one-row.mtx"
        self.matrix.write_text(
            "%%MatrixMarket matrix coordinate real general\n"
            "4 4 4\n1 1 1\n1 2 2\n1 3 3\n1 4 4\n"
        )

    def test_matrix_preflight(self):
        args = (BENCH, "-f", "csrmv", "--bench-x", "--file", self.matrix)
        expect_failure("Cannot read --file.*missing.bin", *args, self.matrix.with_name("missing"))
        expect_failure("expected .bin or .mtx", *args, self.matrix.with_suffix(".txt"))

        # Preflight should detect the missing second file without parsing the first.
        empty = self.matrix.with_suffix(".bin")
        empty.touch()
        for routine in ("csr2hyb", "hybmv"):
            args = (BENCH, "-f", routine, "--hybpart", "2", "--bench-x", "--file", empty)
            expect_failure("Cannot read --file.*missing.bin", *args, empty.with_name("missing"))

    def test_matrix_width(self):
        for routine, partition, options in (
            ("csr2hyb", "MAX", ["--hybpart", "2"]),
            ("hybmv", "MAX", ["--hybpart", "2"]),
            ("csr2hyb", "USER", ["--hybpart", "1", "--ell_width", "4"]),
        ):
            with self.subTest(routine=routine, partition=partition):
                command = [BENCH, "-f", routine, "--file", self.matrix, *options]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertGreater(result.returncode, 0)
                self.assertIn(
                    f"invalid ELL width 4 for {partition} partition; expected 0 to 2", result.stderr
                )
                self.assertNotIn("msec", result.stdout)

    def test_gtsv_stride(self):
        for routine in ("gtsv2", "gtsv2_nopivot", "gtsv2_strided_batch"):
            with self.subTest(routine=routine):
                batched = routine == "gtsv2_strided_batch"
                stride = "batch_stride" if batched else "ldb"
                output = self.matrix.with_name(f"{routine}.json")
                command = [BENCH, "-f", routine, "-m", "128", "-v", "1", "-i", "1"]
                command.extend(["--batch_count" if batched else "-n", "2"])
                command.extend(["--bench-x", "--ld_multiplier_A", "1", "3", "--bench-o", output])
                subprocess.run(command, check=True)
                rows = json.loads(output.read_text())["results"]
                self.assertEqual(len(rows), 2)
                for row, multiplier in zip(rows, (1, 3)):
                    data = row["timing"]
                    params = dict(zip(data["raw_legend"].split(), data["raw_data"].split()))
                    self.assertEqual(params["ld_multiplier_A"], str(multiplier))
                    self.assertEqual(params[stride], str(128 * multiplier))
                    self.assertEqual(params["verified"], "yes")

    def test_json_output(self):
        output = self.matrix.with_suffix(".json")

        def run(*options):
            command = [BENCH, "-f", "csr2hyb", "--file", self.matrix, "-v", "1", "-i", "1"]
            command.extend(["--bench-x", "--hybpart", "0", "1", "--bench-o", output, *options])
            result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
            self.assertEqual("msec" in result.stdout, "--bench-std" in options)
            rows = [item["timing"] for item in json.loads(output.read_text())["results"]]
            self.assertEqual(len(rows), 2)
            output.unlink()
            return rows

        for normal, printed, width in zip(run(), run("--bench-std"), ("1", "0")):
            for key in ("raw_legend", "raw_data"):
                self.assertEqual(normal[key], printed[key])
            params = dict(zip(printed["raw_legend"].split(), printed["raw_data"].split()))
            self.assertEqual(params["verified"], "yes")
            self.assertEqual(params["ell_width"], width)
            self.assertNotIn("msec", params)
        for row in run("--bench-std", "--bench-no-rawdata"):
            self.assertNotIn("raw_legend", row)
            self.assertNotIn("raw_data", row)


if __name__ == "__main__":
    BENCH = sys.argv.pop(1)
    unittest.main()
