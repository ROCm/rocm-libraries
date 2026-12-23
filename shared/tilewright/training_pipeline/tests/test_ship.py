"""The shipping recipe (lib/ship.py): recipe checks, held-out and L2 guards, prior fit and sidecars, the manifest; the
label-run rules it relies on (lib/shapes.py operand bounds and seed.exclude, lib/caps_sampler.py, the pre-split file of
lib/subcells.py) and the datatype templates (configs/ship, scripts/ship_render_config.py)."""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lib import caps_sampler
from lib import contexts as ctxlib
from lib import shapes
from lib import ship as shiplib
from lib import subcells as sc
from lib.grid import all_cell_labels

PIPELINE_DIR = Path(__file__).resolve().parent.parent
GIB2 = 1 << 31
# A made-up device: the templates take every device value from the host profile.
HIP_L2 = 2 * 1024 * 1024
HOST_VALUES = {
    "N_CU": 8,
    "LDS_BYTES": 64 * 1024,
    "L2_BYTES": HIP_L2,
    "NUM_XCD": 1,
    "DEVICE_MEMORY_GIB": 16,
    "SEED": 7,
}
PROFILE_FILES = {
    "bbs_tn": ("caps_bbs_tn.json", "blocklist_bbs_tn.tsv", "extra_shapes_bbs_tn.csv"),
    "f4bs_mx_tn": ("caps_f4bs_mx_tn.json", "extra_shapes_f4bs_mx_tn.csv"),
}


def _render(tmp_path, dtype, mode="label", host_config=None, values=HOST_VALUES, sets=()):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / "held_out_union.yaml").write_text("- [1024, 1024, 1024, 1]\n- [7, 8, 9, 1]\n")
    for name in PROFILE_FILES[dtype]:
        (cfg_dir / name).write_text("")
    host = tmp_path / "host.yaml"
    host.write_text(yaml.safe_dump({"values": dict(values), "config": host_config or {}}))
    paths = dict(DEVICES="0,1,2", SRC=str(tmp_path), BUILD=str(tmp_path), ROCM=str(tmp_path), COTENANT=str(tmp_path / "ct"))
    out = tmp_path / f"{dtype}_{mode}.yaml"
    cmd = [sys.executable, "-B", str(PIPELINE_DIR / "scripts" / "ship_render_config.py"), "--dtype", dtype, "--mode", mode,
           "--cfg-dir", str(cfg_dir), "--host", str(host), "--out", str(out)]
    cmd += [f"--set={k}={v}" for k, v in paths.items()] + [f"--set={s}" for s in sets]
    res = subprocess.run(cmd, cwd=PIPELINE_DIR, capture_output=True, text=True)
    return res, out


@pytest.mark.parametrize("dtype", ["bbs_tn", "f4bs_mx_tn"])
def test_templates_render_to_valid_shipping_configs(tmp_path, dtype):
    res, out = _render(tmp_path, dtype)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "CFG_OK" in res.stdout
    cfg = yaml.safe_load(out.read_text())
    assert shiplib.enabled(cfg) and shiplib.recipe_problems(cfg) == [] and shiplib.host_rule_problems(cfg) == []
    assert cfg["hardware"]["l2_bytes"] == cfg["ship"]["hip_l2_bytes"] == HIP_L2
    assert (cfg["hardware"]["n_cu"], cfg["seed"]["seed"]) == (HOST_VALUES["N_CU"], HOST_VALUES["SEED"])
    env = cfg["runtime"]["env"]
    assert env["TW_BENCH_FLUSH"] == "false" and env["TW_FAULT_RERUN"] == "0"
    assert env["TW_HOST_SHAPE_RULE"].split(",") == list(shiplib.REQUIRED_HOST_RULES)
    assert env["TW_SHAPE_CAPS"] == str((tmp_path / "cfg" / PROFILE_FILES[dtype][0]).resolve())
    assert cfg["audit"]["held_out"] == [str((tmp_path / "cfg" / "held_out_union.yaml").resolve())]
    assert cfg["ship"]["held_out"] == []
    assert cfg["ship"]["cascade_keys"] == 20 and cfg["ship"]["cascade_variants"] == [32]
    assert cfg["ship"]["package"] is False and not shiplib.packaging(cfg)
    res, out = _render(tmp_path, dtype, mode="retrain")
    assert res.returncode == 0, res.stdout + res.stderr
    assert shiplib.packaging(yaml.safe_load(out.read_text()))
    if dtype == "f4bs_mx_tn":
        assert cfg["hipblaslt"]["a_type"] == "f4_r" and cfg["hipblaslt"]["scaleA"] == 3
        assert cfg["library"]["kind"] == "origami" and env["TW_EXTRA_SHAPES_FROM_ROUND"] == "1"
    else:
        assert cfg["library"]["kind"] == ["origami", "bok"] and env["TW_EXTRA_SHAPES_FROM_ROUND"] == "3"


def test_host_profile_and_extra_held_out_lists(tmp_path):
    """The host profile's config overlay carries the shapes that host must not run (seed.exclude); extra held-out
    lists (a datatype's own evaluation sets) are named at render time and join the union."""
    extra = []
    for i, rows in enumerate(("- [64, 64, 64, 1]\n", "- [96, 32, 128, 4]\n- [7, 8, 9, 1]\n")):
        p = tmp_path / f"eval_{i}.yaml"
        p.write_text(rows)
        extra.append(str(p))
    rules = [{"min_m": 7, "max_m": 7, "min_n": 9, "max_n": 9, "min_k": 11, "max_k": 11}, {"k_not_multiple_of": 2, "min_k": 65}]
    res, out = _render(tmp_path, "f4bs_mx_tn", host_config={"seed": {"exclude": rules}},
                       sets=["EXTRA_HELD_OUT=" + ",".join(extra)])
    assert res.returncode == 0, res.stdout + res.stderr
    cfg = yaml.safe_load(out.read_text())
    assert cfg["seed"]["exclude"] == rules and cfg["seed"]["seed"] == HOST_VALUES["SEED"]
    f = shapes.ShapeFilter.from_config(cfg)
    assert not f.accepts(7, 9, 11, 1) and not f.accepts(7, 9, 11, 2) and f.accepts(7, 9, 12, 1)
    assert not f.accepts(8, 8, 65, 1) and f.accepts(8, 8, 63, 1)
    assert cfg["ship"]["held_out"] == extra
    union, rec = shiplib.held_out_union(cfg)
    assert len(rec["lists"]) == 3 and rec["n_gemms"] == 4 and (96, 32, 128, 4) in union
    res, _ = _render(tmp_path, "f4bs_mx_tn", values={k: v for k, v in HOST_VALUES.items() if k != "L2_BYTES"})
    assert res.returncode != 0 and "L2_BYTES" in res.stdout + res.stderr


def test_recipe_checks_name_every_correction_left_off(tmp_path):
    _res, out = _render(tmp_path, "bbs_tn")
    cfg = yaml.safe_load(out.read_text())
    for dotted, value, word in (
        ("runtime.env.TW_BENCH_FLUSH", "true", "icache"),
        ("runtime.env.TW_FAULT_RERUN", "1", "TW_FAULT_RERUN"),
        ("runtime.env.TW_HOST_SHAPE_RULE", "op31", "TW_HOST_SHAPE_RULE"),
        ("train.stage1_recall_weight", 0.0, "recall"),
        ("train.whitelist", "view-key", "whitelist"),
        ("validate.structural_split_min_octaves", 6.0, "pre-split"),
        ("hardware.l2_bytes", 2 * HIP_L2, "l2_bytes"),
    ):
        bad = json.loads(json.dumps(cfg))
        *parents, leaf = dotted.split(".")
        node = bad
        for p in parents:
            node = node[p]
        node[leaf] = value
        problems = shiplib.recipe_problems(bad)
        assert any(word in p for p in problems), (dotted, problems)
    bad = json.loads(json.dumps(cfg))
    bad["train"]["whitelist"] = "view-key"
    bad["ship"]["allow_off"] = ["whitelist"]
    assert shiplib.recipe_problems(bad) == []
    assert shiplib.recipe_problems({"ship": {"enabled": False}}) == []


def test_an_unknown_host_rule_clause_is_refused():
    def cfg(rule):
        return {"runtime": {"env": {"TW_HOST_SHAPE_RULE": rule}}}

    assert shiplib.host_rule_problems(cfg("op31,ob31")) == [] and shiplib.host_rule_problems({}) == []
    (problem,) = shiplib.host_rule_problems(cfg("op31,zz9"))
    assert "zz9" in problem and "seed.exclude" in problem


def test_stage05_command_must_be_the_recipe():
    cfg = {"ship": {"enabled": True}}
    good = SimpleNamespace(whitelist="none", cascade_k=32, stage1_recall_weight=0.1, served_candidates=True,
                           weight_dtype="int8", catastrophe_weight=0.0, repeat_aggregation="median",
                           current_round_dir=Path("t"), library_stem="s")
    assert shiplib.command_problems(cfg, good, "v4p") == []
    assert any("v4p" in p for p in shiplib.command_problems(cfg, good, "v3"))
    hinge = SimpleNamespace(**{**vars(good), "catastrophe_weight": 0.3})
    assert any("hinge" in p for p in shiplib.command_problems(cfg, hinge, "v4p"))
    assert shiplib.command_problems({"ship": {"enabled": True, "allow_off": ["hinge"]}}, hinge, "v4p") == []


PN_ARGS = ["--pseudo-negatives", "targeted", "--unmeasured-samples", "16", "--unmeasured-margin", "1.0",
           "--unmeasured-weight", "0.1"]
PN_CONFIG = {"train": {"pseudo_negatives": "targeted", "unmeasured_samples": 16, "unmeasured_margin": 1.0,
                       "unmeasured_weight": 0.1}}


def _bench_dir(d, plan, listed):
    """A stage04 output `d`: the enrich_summary.json stage04 writes for a bench of `plan` (listed kernels counted
    when `listed`)."""
    d.mkdir(parents=True)
    counters = {"gemms_in_plan": 3, **({"listed_kernels": 12} if listed else {})}
    (d / shiplib.SUMMARY_FILE).write_text(json.dumps({"plan": str(plan), "counters": counters}))
    return d


def _label_round(run, r, listed, plans=("plan.json",)):
    """round_<r>/stage04 of a label run benched from the planner's plan, with the planner's files `plans` in
    round_<r>/stage02."""
    rd = run / f"round_{r}"
    for rel in plans:
        p = rd / "stage02" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}\n")
    return _bench_dir(rd / "stage04", rd / "stage02" / "plan.json", listed)


def _other_lists(root):
    """Data benched from the kernel lists of a plan the planner did not write."""
    plan = root / "bench" / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text("{}\n")
    return _bench_dir(root / "bench" / "data", plan, listed=True)


def test_planner_listed_rounds_add_their_plans_and_the_pseudo_negatives(tmp_path):
    run = tmp_path / "run"
    exh = _label_round(run, 0, listed=False)
    other = _other_lists(tmp_path)
    lst = _label_round(run, 1, listed=True, plans=("plan.json", "seed/plan.json"))
    pdir = run / "round_1" / "stage02"
    want = ["--plan", str(pdir / "plan.json"), "--plan", str(pdir / "seed" / "plan.json")] + PN_ARGS
    none = {"listed_dirs": 0, "planner_dirs": [], "missing": [], "other_listed_dirs": 0}
    assert shiplib.list_training_args(PN_CONFIG, [exh]) == ([], none)
    assert shiplib.list_training_args(PN_CONFIG, [exh, other]) == ([], {**none, "other_listed_dirs": 1})
    args, rec = shiplib.list_training_args(PN_CONFIG, [exh, other, lst])
    assert args == want
    assert rec == {"listed_dirs": 1, "planner_dirs": [str(pdir)], "missing": [], "other_listed_dirs": 1}
    # A merged copy reads the plan its stage04 recorded, a stage04b slice the count of the stage04 it was cut from;
    # a planner directory is passed once.
    copy = tmp_path / "merged" / "src__0001"
    copy.mkdir(parents=True)
    shutil.copy(lst / shiplib.SUMMARY_FILE, copy / shiplib.SUMMARY_FILE)
    part = run / "round_1" / "stage04b" / "train"
    part.mkdir(parents=True)
    (part / shiplib.SUMMARY_FILE).write_text(
        json.dumps({"plan": str(pdir / "plan.json"), "slice": "train", "slice_of": str(lst), "rows": 1}))
    for dirs in ([copy], [part], [lst, copy, part]):
        assert shiplib.list_training_args(PN_CONFIG, dirs)[0] == want

    ccfg = {**PN_CONFIG, "hardware": {"n_cu": 8},
            "contexts": {"replan": True, "list": [{"cu_budget": 0}, {"cu_budget": 4, "cotenant": True}],
                         "holdout": [{"cu_budget": 2}]}}
    found = ctxlib.contexts_from_config(ccfg, 8)
    for c in found:
        p = pdir / "contexts" / c.label / "plan.json"
        p.parent.mkdir(parents=True)
        p.write_text("{}\n")
    trained = [c for c in found if not c.holdout]
    assert trained and len(trained) < len(found)
    replans = [x for c in trained
               for x in ("--context-plan", str(c.cu_budget), c.schedule, str(pdir / "contexts" / c.label / "plan.json"))]
    assert shiplib.list_training_args(ccfg, [lst])[0] == want[:4] + replans + PN_ARGS
    assert shiplib.list_training_args({**ccfg, "contexts": {**ccfg["contexts"], "replan": False}}, [lst])[0] == want

    shutil.rmtree(pdir)
    (tmp_path / "bench" / "plan.json").unlink()
    for cfg in (PN_CONFIG, {"train": {"unmeasured_samples": 8}}):
        with pytest.raises(shiplib.ShipError, match="no plan"):
            shiplib.list_training_args(cfg, [exh, other, lst])
    assert shiplib.list_training_args(PN_CONFIG, [exh, other]) == ([], {**none, "other_listed_dirs": 1})
    args, rec = shiplib.list_training_args({"train": {"pseudo_negatives": "none", "unmeasured_samples": 0}}, [lst])
    assert args == ["--pseudo-negatives", "none", "--unmeasured-samples", "0"] and rec["missing"] == [str(lst)]


def _retrain_stage05_argv(tmp_path, cfg_path, dirs, name):
    """scripts/ship_retrain.sh on `dirs` (DATA, an existing tree) with a python that writes stage05's arguments to
    argv.txt and fails instead of training: (the result, those arguments or None, RETRAIN_VERDICT)."""
    shim = tmp_path / "py"
    argv = tmp_path / "argv.txt"
    shim.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = stages/stage05_train.py ]; then shift; printf "%s\\n" "$@" > "{argv}"; exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    shim.chmod(0o755)
    tree = tmp_path / "tree"
    (tree / "stage04b").mkdir(parents=True, exist_ok=True)
    (tree / "stage04b" / "splits.json").write_text("{}\n")
    data = tmp_path / f"{name}_dirs.json"
    data.write_text(json.dumps([str(d) for d in dirs]))
    if argv.exists():
        argv.unlink()
    out = tmp_path / name
    env = {**os.environ, "PY": str(shim), "DATA": str(data), "TREE": f"dir:{tree}", "NICE": "0"}
    res = subprocess.run(["bash", str(PIPELINE_DIR / "scripts" / "ship_retrain.sh"), str(cfg_path), str(out),
                          str(tmp_path)], env=env, capture_output=True, text=True)
    return res, argv.read_text().splitlines() if argv.is_file() else None, (out / "RETRAIN_VERDICT").read_text()


def test_retrain_trains_planner_listed_data_with_their_plans_and_pseudo_negatives(tmp_path):
    res, cfg_path = _render(tmp_path, "bbs_tn", mode="retrain")
    assert res.returncode == 0, res.stdout + res.stderr
    assert yaml.safe_load(cfg_path.read_text())["train"]["pseudo_negatives"] == "targeted"
    run = tmp_path / "run"
    exh = _label_round(run, 0, listed=False)
    other = _other_lists(tmp_path)
    lst = _label_round(run, 1, listed=True)
    tail = ["--catastrophe-weight", "0", "--catastrophe-margin", "1.0"]

    res, argv, _ = _retrain_stage05_argv(tmp_path, cfg_path, [exh, other], "unplanned")
    assert argv is not None, res.stdout + res.stderr
    assert argv[-4:] == tail and "--plan" not in argv and "--pseudo-negatives" not in argv

    res, argv, _ = _retrain_stage05_argv(tmp_path, cfg_path, [exh, other, lst], "planned")
    assert argv is not None, res.stdout + res.stderr
    plan = str(run / "round_1" / "stage02" / "plan.json")
    assert argv[argv.index("--catastrophe-weight"):] == tail + ["--plan", plan] + PN_ARGS

    shutil.rmtree(run / "round_1" / "stage02")
    res, argv, verdict = _retrain_stage05_argv(tmp_path, cfg_path, [exh, other, lst], "no_plan")
    assert res.returncode != 0 and argv is None
    assert verdict.startswith("FAILED") and "no plan" in verdict


def test_held_out_scan_refuses_any_held_out_training_gemm(tmp_path):
    held = tmp_path / "ho.yaml"
    held.write_text("- [1024, 1024, 1024, 1]\n")
    cfg = {"ship": {"enabled": True, "held_out": [str(held)]}}
    gemms = [{"m": 1, "n": 2, "k": 3, "batch_count": 1}, {"m": 1024, "n": 1024, "k": 1024, "batch_count": 2}]
    rec = shiplib.enforce_held_out(cfg, gemms, "test")
    assert rec["hits"] == 0 and rec["n_gemms"] == 1 and rec["scanned_gemms"] == 2
    with pytest.raises(shiplib.ShipError, match="held out"):
        shiplib.enforce_held_out(cfg, gemms + [{"m": 1024, "n": 1024, "k": 1024, "batch_count": 1}], "test")
    with pytest.raises(shiplib.ShipError, match="held-out lists"):
        shiplib.held_out_union({"ship": {"enabled": True}})


def test_l2_guard_compares_hip_l2_with_the_config_and_every_record(tmp_path):
    hw = SimpleNamespace(n_cu=8, lds_bytes=HOST_VALUES["LDS_BYTES"], l2_bytes=HIP_L2)
    cfg = {"ship": {"enabled": True, "hip_l2_bytes": HIP_L2}}
    run = tmp_path / "run"
    (run / "round_0" / "stage04").mkdir(parents=True)
    rec = shiplib.check_training_hardware(cfg, hw, "gfx1250", [run / "round_0" / "stage04"])
    assert rec["l2_bytes"] == HIP_L2 and rec["platform_files"] == []
    other = SimpleNamespace(**{**vars(hw), "l2_bytes": 3 * HIP_L2})
    with pytest.raises(shiplib.ShipError, match="differs from HIP"):
        shiplib.check_training_hardware(cfg, other, "gfx1250", [])
    with pytest.raises(shiplib.ShipError, match="hip_l2_bytes"):
        shiplib.check_training_hardware({"ship": {"enabled": True}}, hw, "gfx1250", [])
    for values, ok in (({"hip": 3 * HIP_L2}, False), ({"sysfs": 3 * HIP_L2}, False), ({"hip": HIP_L2, "sysfs": 5}, True)):
        dv = {src: {"l2_bytes": v} for src, v in values.items()}
        (run / "platform.json").write_text(json.dumps({"device_values": dv}))
        if ok:
            rec = shiplib.check_training_hardware(cfg, hw, "gfx1250", [run / "round_0" / "stage04"])
            assert rec["platform_files"][0]["l2_bytes"] == values
        else:
            with pytest.raises(shiplib.ShipError, match="label runs recorded"):
                shiplib.check_training_hardware(cfg, hw, "gfx1250", [run / "round_0" / "stage04"])


def _rows(seed, n=40):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        nk = 12
        kc = rng.uniform(1, 3, nk)
        kc[rng.integers(0, nk, 3)] = np.inf
        rows.append({"kcost": kc, "kE": rng.normal(0, 1, nk), "sdE": 1.0, "F6": rng.normal(0, 1, (nk, 6))})
    return rows


def test_prior_fit_is_deterministic_and_its_sidecar_binds_the_model():
    a, b = shiplib.fit_prior(_rows(1), iters=50), shiplib.fit_prior(_rows(1), iters=50)
    assert a == b and len(a["weights"]) == 6 and all(np.isfinite(a["weights"]))
    header = {"feature_catalog_hash": "abc", "feature_spec_hash": 7, "trained_view_keys": [1, 2, 3],
              "provenance": {"training_data_hash": "sha256:x"}}
    text = shiplib.prior_text(header, a)
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    assert lines[:6] == ["tilewright_first_pass_prior 1", "catalog abc", "spec_hash 7", "trained_keys 3",
                         "training_data sha256:x", "scale std_e 1"]
    assert [l.split()[1] for l in lines[6:]] == list(shiplib.PRIOR_FEATURES)
    veto = {"rule": {"thr": 0.5, "nmin": 8}, "cells": {"B": ["0000000000000002"], "A": ["0000000000000001"]}}
    vt = [l for l in shiplib.veto_text(header, ["A", "B", "C"], veto).splitlines() if not l.startswith("#")]
    assert vt[0] == "tilewright_cell_veto 1" and vt[5:] == ["cell A 0000000000000001", "cell B 0000000000000002"]
    with pytest.raises(shiplib.ShipError):
        shiplib.veto_text(header, ["A"], veto)


def test_manifest_round_trip_and_tamper(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x")
    (tmp_path / "v").mkdir()
    (tmp_path / "v" / "b.prior").write_text("y")
    shiplib.write_manifest(tmp_path)
    assert shiplib.verify_manifest(tmp_path) == []
    (tmp_path / "v" / "b.prior").write_text("z")
    assert shiplib.verify_manifest(tmp_path) == ["v/b.prior"]


def test_ob31_counts_each_operand_at_its_own_bytes():
    ex = shapes.host_rule_excluded
    bf = shapes.ShapeFilter(memory_budget_bytes=1 << 40)
    f4 = shapes.ShapeFilter(memory_budget_bytes=1 << 40, a_type="f4_r", b_type="f4_r", c_type="bf16_r", d_type="bf16_r",
                            scale_a=3, scale_b=3)

    def ob(f, s):
        return ex(*s, {"ob31"}, f.max_bpe, f.operand_bytes(*s))

    for s, want in (((32768, 32768, 1, 1), True), ((32768, 32767, 1, 1), False), ((64, 64, 64, 262144), True),
                    ((64, 64, 64, 262143), False), ((16, 2**26, 2, 1), True), ((16, 2**26 - 1, 2, 1), False)):
        assert ob(bf, s) is want and ex(*s, {"ob31"}, 2.0) is want, s
    r = random.Random(42)
    for _ in range(20000):
        m, n, k = (int(2 ** r.uniform(0, 21)) for _ in range(3))
        b = 1 if r.random() < 0.8 else int(2 ** r.uniform(1, 12))
        assert ob(bf, (m, n, k, b)) == ex(m, n, k, b, {"ob31"}, 2.0)
    assert not ob(f4, (1024, 1, 1 << 21, 1)) and ob(f4, (1024, 1, 1 << 22, 1)) and ob(f4, (32768, 32768, 64, 1))
    assert not ob(f4, (32768, 32766, 64, 1))
    assert not ob(f4, (2**20, 64, 2048, 1)) and ex(2**20, 64, 2048, 1, {"op31"})
    assert f4.operand_bytes(64, 32, 96, 2) == (64 * 96, 32 * 96, 64 * 32 * 4, 64 * 32 * 4, 2 * 64 * 3, 2 * 32 * 3)
    assert ex(2**16, 2**16, 1, 1, set()) is False


def test_exclude_rules_take_products_operands_and_k_multiples():
    rules = shapes.parse_exclude_rules([
        {"k_not_multiple_of": 8, "min_k": 1000, "min_batch": 2},
        {"min_mnp": 10**6, "max_k": 4},
        {"min_op": 2**24},
        {"min_mnb": 10**5, "max_mnb": 10**5},
    ])

    def ex(m, n, k, b):
        return shapes.is_excluded(m, n, k, b, rules)

    assert ex(16, 16, 1001, 2) and not ex(16, 16, 1001, 1) and not ex(16, 16, 1008, 2)
    assert ex(1000, 1000, 4, 1) and not ex(1000, 1000, 5, 1) and not ex(999, 1000, 4, 1)
    assert ex(4096, 1, 4096, 1) and not ex(4096, 1, 4095, 1)
    assert ex(100, 100, 4, 10) and not ex(100, 100, 4, 11)
    with pytest.raises(ValueError, match="at least 2"):
        shapes.parse_exclude_rules([{"k_not_multiple_of": 1}])
    with pytest.raises(ValueError, match="unknown"):
        shapes.parse_exclude_rules([{"k_odd": 1}])


def _caps(**over):
    doc = {
        "eps": 0.05,
        "rounds_sat": 20,
        "min_chunk": 8,
        "split_margin": 2,
        "compete_fill": 0.5,
        "n_cu": 8,
        "mn_cap": 2**31 - 1,
        "k_steady": 4096,
        "k_cap_hard": 2**16,
        "m_cap_hard": 2**16,
        "b_cap_hard": 64,
        "batch_cap_mode": "hard",
        "mt_m_values": [16, 32, 64],
        "mt_n_values": [16, 32, 64],
        "du_values": [64, 128],
        "group_columns": ["mt_m", "mt_n", "du", "cm", "cn", "occ", "layout", "m_mult", "n_mult", "kernels"],
        "kernel_groups": [[32, 32, 64, 1, 1, 2, 0, 1, 1, 1], [64, 64, 128, 2, 1, 1, 1, 1, 1, 1]],
    }
    doc.update(over)
    return caps_sampler.Caps(doc)


def test_caps_multiples_and_the_sampler_draws_onto_them():
    c = _caps(m_mult=2, n_mult=2, k_mult=32)
    assert c.within(64, 64, 64) and not c.within(65, 64, 64) and not c.within(64, 63, 64) and not c.within(64, 64, 48)
    assert _caps().within(65, 63, 47)
    f = shapes.ShapeFilter(memory_budget_bytes=GIB2, a_type="f4_r", b_type="f4_r", scale_a=3, scale_b=3)

    def accepts(m, n, k, b):
        return f.accepts(m, n, k, b) and c.within(m, n, k, b)

    boxes = [((1, 32), (1, 32), (32, 512)), ((33, 4096), (1, 64), (64, 8192)), ((513, 8192), (513, 8192), (512, 65536))]
    drawn = 0
    for i, box in enumerate(boxes):
        for batched in (False, True):
            got = c.synthesize(box, batched, 24, random.Random(i), accepts, n_strata=2, batched_max_dim=8192)
            drawn += len(got)
            for m, n, k, b in got:
                assert m % 2 == 0 and n % 2 == 0 and k % 32 == 0 and accepts(m, n, k, b)
    assert drawn > 50
    snap = caps_sampler._snap
    assert snap(7, 1, 100, 4) == 8 and snap(99, 1, 100, 32) == 96 and snap(3, 1, 3, 4) is None and snap(5, 1, 10, 1) == 5


def test_tree_split_edges_follow_the_cu_count():
    fracs = (16, 12, 8, 6, 4, 3, 2)
    for count in (8, 600):
        assert list(_caps(n_cu=count).tree_edges) == [count // f for f in fracs]
    c = _caps(n_cu=count)
    for t in range(65, count):
        want = max(f for f in fracs + (1,) if t * f <= count)
        F = c.fmax(np.array([[t]]), np.array([[1]]), np.array([[1]]))
        assert F[0, 0] == want, t


def test_round_0_takes_the_run_directory_presplit_file(tmp_path):
    run = tmp_path / "run"
    (run / "round_0").mkdir(parents=True)
    (run / "round_1" / "stage04b").mkdir(parents=True)
    rounds = [run / "round_0", run / "round_1"]
    assert sc.load_cumulative_split_tree(rounds) == {}
    cells = all_cell_labels()[:2]
    rules = [sc.build_split_rule(cells[0], "K", 100), sc.build_split_rule(cells[1], "M", 48)]
    sc.write_splits_json(run / sc.PRESPLIT_FILE, 0, rules)
    tree = sc.load_cumulative_split_tree(rounds)
    assert set(tree) == set(cells) and len(sc.leaves_under(cells[0], tree)) == 2
    assert sc.load_cumulative_split_tree([run / "round_1"]) == {}
    sc.write_splits_json(run / "round_0" / "stage04b" / "splits.json", 0, [])
    assert sc.load_cumulative_split_tree([run / "round_0"]) == {}
