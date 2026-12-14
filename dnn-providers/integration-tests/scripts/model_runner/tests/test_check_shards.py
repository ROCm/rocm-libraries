# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_shards  # noqa: E402


def write_log(path, positions):
    lines = ["some other output\n"]
    for i in positions:
        lines.append(
            f"MR op=_selftest name=SelfTest.fp32_{i:016x} key={i:016x} verdict=PASS "
            f"engine=GPU_REF gpu=gfx942 i={i}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return str(path)


def test_round_robin_shards_pass(tmp_path):
    logs = [write_log(tmp_path / f"s{k}.log", range(k, 10, 3)) for k in range(3)]
    assert check_shards.main(logs + ["--expected-count", "10"]) == 0


def test_overlap_fails(tmp_path, capsys):
    logs = [
        write_log(tmp_path / "s0.log", [0, 1, 2]),
        write_log(tmp_path / "s1.log", [2, 3]),
    ]
    assert check_shards.main(logs + ["--expected-count", "4"]) == 1
    assert "position 2" in capsys.readouterr().out


def test_missing_position_fails(tmp_path):
    logs = [write_log(tmp_path / "s0.log", [0, 2]), write_log(tmp_path / "s1.log", [1])]
    assert check_shards.main(logs + ["--expected-count", "4"]) == 1


def test_unbalanced_sizes_fail(tmp_path):
    logs = [
        write_log(tmp_path / "s0.log", [0, 1, 2]),
        write_log(tmp_path / "s1.log", [3]),
    ]
    assert check_shards.main(logs + ["--expected-count", "4"]) == 1


def test_position_outside_the_run_fails(tmp_path):
    logs = [write_log(tmp_path / "s0.log", [0, 1]), write_log(tmp_path / "s1.log", [2])]
    assert check_shards.main(logs + ["--expected-count", "2"]) == 1
