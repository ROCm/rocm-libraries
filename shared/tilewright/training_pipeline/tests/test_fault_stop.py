"""stage03 with TW_FAULT_RERUN=0: a line whose bench reports a fatal error is not benched again and the
node stops."""
import json
import os
from pathlib import Path

import stage03_load_balance_offline_tuning as s03
from test_stage03_load_balance_offline_tuning import GEMMS, _fault_run, _key, fake_bench  # noqa: F401


def _yamls_with(yaml_dir, g):
    text = f"M: {g.m}, N: {g.n}, K: {g.k}, batch_count: {g.batch}"
    return [p for p in sorted(Path(yaml_dir).glob("*.yaml")) if text in p.read_text()]


def _shape(g):
    return [g.m, g.n, g.k, g.batch]


def test_without_reruns_the_line_is_benched_once_and_the_node_stops(tmp_path, fake_bench, monkeypatch):
    """TW_FAULT_RERUN=0: the line whose bench reports a fatal error is benched by no other process (no
    re-run, no retry pass); its record is kept, the store holds the node and the stage stops (exit 3)."""
    monkeypatch.setenv("TW_FAULT_RERUN", "0")
    g = GEMMS[2]
    yamls = tmp_path / "yamls"
    yamls.mkdir()
    rc, out, summary, store, ran = _fault_run(
        tmp_path, fake_bench, monkeypatch, memory_fault=[_key(g)], yaml_dir=str(yamls)
    )
    logs = "".join(p.read_text() for p in sorted(out.rglob("block_*.log")))
    assert "*** ERROR:" not in logs and "TW_FAULT_RERUN=0" in logs
    assert list((out / "aborted").iterdir())
    assert rc == s03.procs.WEDGED_EXIT
    (held,) = store.held(s03.node_faults.node_name())
    assert held["code"] == 700 and "TW_FAULT_RERUN=0" in held["why"]
    assert held["shape"] == _shape(g)
    (path,) = (out / s03.FAULTS_DIR).glob("*.json")
    rec = json.loads(path.read_text())
    assert (rec["code"], rec["decision"], rec["why"]) == (700, s03.FAULT_STOP, s03.FAULT_WHY)
    assert "rerun" not in rec
    assert not [p for p in ran if p.get("launch_blocking") == "1"]
    assert len(_yamls_with(yamls, g)) == 1


def test_after_a_reset_the_line_stays_out(tmp_path, fake_bench, monkeypatch):
    """Once the node is reset, the next run of the stage leaves that line out of every block. The line
    set then differs from the resume journal's, so the earlier outputs move to superseded/ and the other
    lines are benched anew."""
    monkeypatch.setenv("TW_FAULT_RERUN", "0")
    g = GEMMS[2]
    rc, out, _, store, _ = _fault_run(tmp_path, fake_bench, monkeypatch, memory_fault=[_key(g)])
    assert rc == s03.procs.WEDGED_EXIT
    node = s03.node_faults.node_name()
    (held,) = store.held(node)
    reset = store.reset(node, "checked in a test")
    os.utime(reset, (held["epoch"] + 1, held["epoch"] + 1))
    yamls = tmp_path / "yamls"
    yamls.mkdir()
    rc, out, _, store, _ = _fault_run(
        tmp_path, fake_bench, monkeypatch, memory_fault=[_key(g)], yaml_dir=str(yamls)
    )
    assert rc == 0 and store.held(node) == []
    assert _yamls_with(yamls, g) == []
    assert all(_yamls_with(yamls, h) for h in GEMMS[:5] if h is not g)
    assert list((out / "superseded").iterdir())
