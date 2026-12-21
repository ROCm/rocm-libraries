# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``rocke-attention-spec``: validate / explain on the example gallery, without a GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dispatch.attention_spec import cli

EXAMPLES = Path(cli.__file__).parent / "examples"
SINGLE = sorted(
    p for p in EXAMPLES.glob("*.json") if not p.name.startswith("spec_list")
)
LISTS = sorted(EXAMPLES.glob("spec_list*.json"))


def _json_out(capsys) -> list:
    return json.loads(capsys.readouterr().out)


class TestLoadSpecs:
    def test_a_single_spec_is_named_by_its_file(self):
        (name, spec), = cli.load_specs(SINGLE[0])  # fmt: skip
        assert name == str(SINGLE[0])
        assert spec.directions

    def test_every_spec_list_entry_is_loaded_and_named_by_id(self):
        entries = cli.load_specs(LISTS[0])
        assert len(entries) > 1
        assert all(name.startswith(f"{LISTS[0]}:") for name, _ in entries)

    def test_an_unnamed_entry_is_named_by_index(self, tmp_path):
        body = json.loads(LISTS[0].read_text())
        for entry in body["specs"]:
            entry.pop("id", None)
        path = tmp_path / "list.json"
        path.write_text(json.dumps(body))
        names = [name for name, _ in cli.load_specs(path)]
        assert names[0] == f"{path}[0]"

    def test_invalid_json_is_a_spec_error(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json")
        with pytest.raises(cli.SpecError, match="invalid JSON"):
            cli.load_specs(path)

    def test_a_duplicate_key_is_a_spec_error(self, tmp_path):
        path = tmp_path / "dup.json"
        path.write_text(SINGLE[0].read_text().replace("{", '{"dtype": "fp16", ', 1))
        with pytest.raises(cli.SpecError, match="dtype"):
            cli.load_specs(path)
        assert cli.main(["validate", str(path)]) == cli.EXIT_INVALID

    @pytest.mark.parametrize("text", ["[1, 2]", '"examples/train_step.json"'])
    def test_a_top_level_that_is_not_an_object_exits_2(self, tmp_path, text):
        path = tmp_path / "top.json"
        path.write_text(text)
        with pytest.raises(cli.SpecError, match="must be a JSON object"):
            cli.load_specs(path)
        assert cli.main(["validate", str(path)]) == cli.EXIT_INVALID


class TestValidate:
    def test_every_example_validates(self, capsys):
        files = [str(p) for p in SINGLE + LISTS]
        assert cli.main(["validate", *files]) == cli.EXIT_OK
        assert "ok" in capsys.readouterr().out

    def test_json_lists_each_spec_with_its_directions(self, capsys):
        cli.main(["validate", "--json", str(EXAMPLES / "train_step.json")])
        (row,) = _json_out(capsys)
        assert row["directions"] == ["fwd", "bwd"]

    def test_an_invalid_spec_exits_2_naming_the_field(self, tmp_path, capsys):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"schema_version": 1}))
        assert cli.main(["validate", str(path)]) == cli.EXIT_INVALID
        assert "dtype" in capsys.readouterr().err

    def test_a_missing_file_exits_2(self, tmp_path):
        assert cli.main(["validate", str(tmp_path / "nope.json")]) == cli.EXIT_INVALID


class TestExplain:
    def test_a_supported_spec_names_its_candidate(self, capsys):
        code = cli.main(
            ["explain", str(EXAMPLES / "prefill_gqa_causal.json"), "--arch", "gfx950"]
        )
        assert code == cli.EXIT_OK
        assert "attention_unified_2d" in capsys.readouterr().out

    def test_json_carries_the_explain_dict_per_direction(self, capsys):
        cli.main(
            ["explain", "--json", str(EXAMPLES / "train_step.json"), "--arch", "gfx950"]
        )
        (row,) = _json_out(capsys)
        assert set(row["explain"]) == {"fwd", "bwd"}
        assert all(e["supported"] for e in row["explain"].values())

    def test_a_declined_spec_exits_1(self, capsys):
        # No gfx950 forward kernel serves softcap.
        code = cli.main(
            ["explain", str(EXAMPLES / "softcap_sinks.json"), "--arch", "gfx950"]
        )
        assert code == cli.EXIT_FAILED
        assert "DECLINED" in capsys.readouterr().out

    def test_a_long_decline_reason_is_shortened_in_text_mode(self, capsys):
        cli.main(["explain", str(EXAMPLES / "softcap_sinks.json"), "--arch", "gfx950"])
        line = capsys.readouterr().out.strip()
        assert line.endswith("(--json for every reason)")
        assert len(line) < 600

    def test_rdna_reaches_the_wmma_candidate(self, capsys):
        cli.main(["explain", str(EXAMPLES / "decode_paged.json"), "--arch", "gfx1151"])
        assert "attention_rdna_wmma_decode" in capsys.readouterr().out

    def test_num_cus_reaches_the_request(self, capsys):
        cli.main(
            [
                "explain", "--json", str(EXAMPLES / "prefill_gqa_causal.json"),
                "--arch", "gfx950", "--num-cus", "64",
            ]
        )  # fmt: skip
        (row,) = _json_out(capsys)
        assert row["explain"]["fwd"]["target"]["num_cus"] == 64


class TestUsage:
    def test_a_command_is_required(self):
        with pytest.raises(SystemExit):
            cli.main([])

    @pytest.mark.parametrize("flag", ["--iters", "--warmup"])
    def test_negative_counts_are_rejected(self, flag):
        with pytest.raises(SystemExit):
            cli.main(["run", str(SINGLE[0]), flag, "-1"])

    def test_the_console_script_is_declared(self):
        pyproject = Path(cli.__file__).parents[2] / "pyproject.toml"
        if not pyproject.is_file():
            pytest.skip("an installed tree has no pyproject.toml")
        assert (
            'rocke-attention-spec = "dispatch.attention_spec.cli:main"'
            in pyproject.read_text()
        )
