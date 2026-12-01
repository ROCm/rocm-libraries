# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare_bundles  # noqa: E402

XML = """<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
  <testsuite name="quick_SdpaFwdPlan_Bias">
    <testcase name="bf16_00000000000000aa" classname="quick_SdpaFwdPlan_Bias" time="0.5"/>
    <testcase name="fp16_00000000000000bb" classname="quick_SdpaFwdPlan_Bias" time="0.1">
      <skipped message="engine not applicable"/>
    </testcase>
  </testsuite>
  <testsuite name="quick_SdpaFwd_bhsd_bf16_hd128_causal_group">
    <testcase name="Case0" classname="quick_SdpaFwd_bhsd_bf16_hd128_causal_group" time="0.2">
      <failure message="mismatch"/>
    </testcase>
  </testsuite>
</testsuites>
"""

LEVELS = (
    "case_id,case_key,dtype_q,head_dim_qk,bias\n"
    "lv-1,00000000000000aa,bf16,d128,present\n"
    "lv-2,00000000000000bb,fp16,d64,-\n"
)


def write_records(path):
    records = [
        {
            "verdict": "PASS",
            "cause": "accepted",
            "values": "dtype_q=bf16,head_dim_qk=d128,bias=absent",
        },
        {
            "verdict": "PASS",
            "cause": "declined",
            "values": "dtype_q=fp16,head_dim_qk=d64,bias=present",
        },
        {
            "verdict": "FAIL",
            "cause": "mismatch",
            "values": "dtype_q=bf16,head_dim_qk=d64,bias=absent",
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def run(tmp_path):
    (tmp_path / "b.xml").write_text(XML, encoding="utf-8")
    (tmp_path / "levels.csv").write_text(LEVELS, encoding="utf-8")
    write_records(tmp_path / "r.jsonl")
    out = tmp_path / "report.md"
    rc = compare_bundles.main(
        [
            "--bundle-xml",
            str(tmp_path / "b.xml"),
            "--records",
            str(tmp_path / "r.jsonl"),
            "--levels",
            str(tmp_path / "levels.csv"),
            "--model-paths",
            str(tmp_path / "r.jsonl"),
            "--output",
            str(out),
        ]
    )
    return rc, out.read_text(encoding="utf-8")


def test_counts_per_setting_value(tmp_path):
    rc, text = run(tmp_path)
    assert rc == 0
    assert "| dtype_q | bf16 | 1/0/1 | 1/0/1 |  |" in text
    assert "| dtype_q | fp16 | 0/1/0 | 0/1/0 |  |" in text
    assert "| bias | present | 0/1/0 | 1/0/0 | bundles |" in text
    assert "| bias | absent | 1/0/1 | 0/0/0 | runner |" in text


def test_values_from_names_and_unread_settings(tmp_path):
    _, text = run(tmp_path)
    assert "| head_dim_qk | d128 | 1/0/0 | 1/0/1 |  |" in text
    assert "| bias | 2 of 3 |" in text
    assert "| 1 | engine not applicable |" in text
    assert "quick_SdpaFwd_bhsd_bf16_hd128_causal_group.Case0" in text


def test_runner_outcome_groups_envelope_causes():
    def outcome(verdict, cause):
        return compare_bundles.runner_outcome({"verdict": verdict, "cause": cause})

    assert outcome("PASS", "accepted") == "accepted"
    assert outcome("PASS", "unclaimed_support") == "accepted"
    assert outcome("PASS", "declined") == "declined"
    assert outcome("PASS", "late_decline") == "declined"
    assert outcome("FAIL", "late_decline") == "failed"
    assert outcome("FAIL", "unclaimed_support_mismatch") == "failed"
    assert outcome("PASS", "defect_skip") == "other"


def test_values_from_name_tokens():
    values = compare_bundles.values_from_name(
        "quick_SdpaFwd_bshd_fp16_hd64_nomask_batch.Case1"
    )
    assert values == {
        "dim_order_q": "bshd",
        "dtype_q": "fp16",
        "head_dim_qk": "d64",
        "head_dim_v": "d64",
        "causal_mask": "absent",
        "batch_packing": "padded",
    }


def test_skip_message_drops_file_line_and_paths():
    text = '/src/Harness.cpp:188\nEngine could not execute bundle "/a/b.json": no\nmore'
    assert (
        compare_bundles.skip_message(text)
        == 'Engine could not execute bundle "<path>": no'
    )
    assert (
        compare_bundles.skip_message("engine not applicable") == "engine not applicable"
    )
    assert compare_bundles.skip_message("") == ""


def test_plain_base_and_changes(tmp_path):
    model = tmp_path / "model.yaml"
    model.write_text(
        "operation: X\naxes:\n  - id: a\n    base: p\n    values: []\n"
        "  - id: b\n    parent: {a: [p]}\n    base: q\n    values: []\n"
        "bases:\n  n: {a: r}\n",
        encoding="utf-8",
    )
    base = compare_bundles.plain_base(str(model))
    assert base == {"a": "p", "b": "q"}
    assert compare_bundles.changes_from_base({"a": "r", "b": "q"}, base) == 1
