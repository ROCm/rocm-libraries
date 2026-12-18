# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare_records  # noqa: E402


def write_records(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(path)


RECORD = {
    "op": "_selftest",
    "name": "SelfTest.fp32_00",
    "key": "00",
    "verdict": "PASS",
    "i": 0,
}


def test_equal_records_match(tmp_path):
    a = write_records(tmp_path / "a.jsonl", [dict(RECORD, wall_ms=1.0)])
    b = write_records(tmp_path / "b.jsonl", [dict(RECORD, wall_ms=1.0)])
    assert compare_records.main([a, b]) == 0


def test_times_differ_only_with_ignore_times_match(tmp_path):
    a = write_records(tmp_path / "a.jsonl", [dict(RECORD, wall_ms=1.0)])
    b = write_records(tmp_path / "b.jsonl", [dict(RECORD, wall_ms=2.0)])
    assert compare_records.main([a, b]) == 1
    assert compare_records.main([a, b, "--ignore-times"]) == 0


def test_verdict_difference_fails(tmp_path, capsys):
    a = write_records(tmp_path / "a.jsonl", [RECORD])
    b = write_records(tmp_path / "b.jsonl", [dict(RECORD, verdict="FAIL")])
    assert compare_records.main([a, b, "--ignore-times"]) == 1
    assert "verdict" in capsys.readouterr().out


def test_record_count_difference_fails(tmp_path):
    a = write_records(tmp_path / "a.jsonl", [RECORD, dict(RECORD, i=1)])
    b = write_records(tmp_path / "b.jsonl", [RECORD])
    assert compare_records.main([a, b]) == 1


def test_malformed_line_is_a_read_error(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text("not json\n", encoding="utf-8")
    b = write_records(tmp_path / "b.jsonl", [RECORD])
    assert compare_records.main([str(a), b]) == 2


def test_sharded_run_matches_unsharded_run(tmp_path):
    cases = [dict(RECORD, i=i, name=f"SelfTest.fp32_{i:02d}") for i in range(4)]
    whole = write_records(tmp_path / "whole.jsonl", cases)
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    write_records(sharded / "records.0of2.jsonl", [cases[0], cases[2]])
    write_records(sharded / "records.1of2.jsonl", [cases[1], cases[3]])
    assert compare_records.main([str(sharded), whole]) == 0
    assert compare_records.main([str(sharded / "records.jsonl"), whole]) == 0


def test_missing_shard_part_is_a_read_error(tmp_path):
    whole = write_records(tmp_path / "whole.jsonl", [RECORD])
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    write_records(sharded / "records.0of2.jsonl", [RECORD])
    assert compare_records.main([str(sharded), whole]) == 2
