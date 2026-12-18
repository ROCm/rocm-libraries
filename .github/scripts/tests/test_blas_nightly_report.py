# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blas_nightly_report import parse_gtest  # noqa: E402


class GTestReportTests(unittest.TestCase):
    def test_stopped_shard_classification(self):
        for diagnostic, reason in (
            ("Aborting tests due to an alarm timeout.", "timeout"),
            ("[ TIMEOUT  ] Suite.Stalled did not finish within 3600 s", "timeout"),
            ("[ CRASHED  ] Suite.Stalled (signal 11)", "crashed"),
        ):
            with self.subTest(
                diagnostic=diagnostic
            ), tempfile.TemporaryDirectory() as temp:
                log = Path(temp) / "shard.log"
                log.write_text(
                    f"[ RUN      ] Suite.Stalled\n{diagnostic}\n", encoding="utf-8"
                )
                why = {}
                counts, status = parse_gtest(str(log), why)
                self.assertEqual(
                    counts, {"Passed": 0, "Failed": 1, "Skipped": 0, "Total": 1}
                )
                self.assertEqual(status, {"Suite.Stalled": "fail"})
                self.assertEqual(why, {"Suite.Stalled": reason})


if __name__ == "__main__":
    unittest.main()
