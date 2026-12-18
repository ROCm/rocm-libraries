# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ledger  # noqa: E402


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def delta(engine="E", gpu="gfx942", add=(), remove=()):
    return {
        "op": "sdpa_fwd",
        "engine": engine,
        "gpu": gpu,
        "add": list(add),
        "remove": list(remove),
    }


def test_apply_adds_and_removes_sorted(tmp_path):
    book = write(tmp_path / "ledger.json", {"engines": {"E": {"gfx942": ["bb", "aa"]}}})
    d = write(tmp_path / "d.json", delta(add=["cc", "aa"], remove=["bb"]))
    assert ledger.main(["apply", d, "--ledger", book]) == 0
    assert json.loads(Path(book).read_text()) == {
        "engines": {"E": {"gfx942": ["aa", "cc"]}}
    }


def test_apply_twice_gives_the_same_file(tmp_path):
    book = write(tmp_path / "ledger.json", {"engines": {}})
    d = write(tmp_path / "d.json", delta(engine="F", gpu="gfx950", add=["k2", "k1"]))
    assert ledger.main(["apply", d, "--ledger", book]) == 0
    first = Path(book).read_text()
    assert ledger.main(["apply", d, "--ledger", book]) == 0
    assert Path(book).read_text() == first
    assert json.loads(first) == {"engines": {"F": {"gfx950": ["k1", "k2"]}}}


def test_several_deltas_and_engines(tmp_path):
    book = str(tmp_path / "new.json")
    d1 = write(tmp_path / "d1.json", delta(add=["a"]))
    d2 = write(tmp_path / "d2.json", delta(engine="F", add=["b"]))
    assert ledger.main(["apply", d1, d2, "--ledger", book]) == 0
    assert json.loads(Path(book).read_text()) == {
        "engines": {"E": {"gfx942": ["a"]}, "F": {"gfx942": ["b"]}}
    }


def test_bad_delta_is_an_error(tmp_path):
    book = write(tmp_path / "ledger.json", {"engines": {}})
    d = write(tmp_path / "d.json", {"op": "sdpa_fwd", "engine": "E", "add": []})
    assert ledger.main(["apply", d, "--ledger", book]) == 2
    assert json.loads(Path(book).read_text()) == {"engines": {}}


def test_default_ledger_path_follows_the_op():
    path = ledger.ledger_path_for("sdpa_fwd")
    assert path.parts[-3:] == ("models", "sdpa-fwd", "ledger.support.json")
    assert ledger.ledger_path_for("_selftest").parts[-2] == "_selftest"
