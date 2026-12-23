#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Render a shipping config: configs/ship/ship_base.yaml.in with a datatype profile (configs/ship/dtype_<name>.yaml)
merged over it, the @KEY@ placeholders filled and a host profile's config overlay merged last, then validated.

  --mode label    the label run's config (run_orchestrator.py validate_config, mode full: schema, recipe checks)
  --mode retrain  the CPU retrain's config (scripts/ship_retrain.sh): schema + recipe checks; host paths of the label
                  run may stay unset

Placeholders (lists comma-separated): CONFIG_ID, the device values N_CU, LDS_BYTES, L2_BYTES (HIP's l2CacheSize),
NUM_XCD, DEVICE_MEMORY_GIB, SEED, DEVICES, SRC, BUILD, ROCM, COTENANT, CAPS, BLOCKLISTS, HELD_OUT, EXTRA_HELD_OUT
(held-out lists beyond HELD_OUT, e.g. a datatype's own evaluation sets), CASCADE (default 20), CASCADE_VARIANTS
(default 32), PRIOR_FIT_SETS (name=dirs;...) and the profile's own (its `defaults`). Files the profile names (`files`)
default to --cfg-dir/<file>, the run's configuration directory (caps, blocklists, extra-shape and held-out lists live
there, not in the repository). Values come from, last one winning: the defaults, the profile, --cfg-dir, the host
profile's `values` and --set KEY=VALUE. An empty value of an env placeholder drops that variable (e.g. EXTRA_SHAPES=
for a run without an extra-shape list).

The host profile (--host, YAML): `values` (placeholder values: the device values, the seed, devices and paths of a
host) and `config` (merged over the rendered config last, e.g. the seed.exclude rules of shapes that host must not
run).

usage: ship_render_config.py --dtype bbs_tn|f4bs_mx_tn --mode label|retrain --cfg-dir DIR --out FILE [--host FILE]
                             [--set K=V ...]
"""
import argparse
import copy
import re
import sys
from pathlib import Path

import yaml

TP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TP))

LIST_KEYS = {"DEVICES": int, "HELD_OUT": str, "EXTRA_HELD_OUT": str, "BLOCKLISTS": str, "CASCADE_VARIANTS": int}
RETRAIN_PLACEHOLDERS = {"DEVICES": "0", "SRC": "/nonexistent/src", "BUILD": "/nonexistent/build",
                        "ROCM": "/nonexistent/rocm", "COTENANT": "/nonexistent/cotenant"}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def flow(values, kind):
    return "[" + ", ".join(str(kind(v)) if kind is int else yaml.safe_dump(str(v)).strip().split("\n")[0] for v in values) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", required=True)
    ap.add_argument("--mode", choices=("label", "retrain"), required=True)
    ap.add_argument("--cfg-dir", required=True, help="the run's configuration directory (the profile's files)")
    ap.add_argument("--host", help="host profile: placeholder values and a config overlay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cdir = TP / "configs" / "ship"
    prof_text = (cdir / f"dtype_{a.dtype}.yaml").read_text()
    prof_meta = yaml.safe_load(re.sub(r"@[A-Z][A-Z0-9_]*@", "x", prof_text))
    host = yaml.safe_load(Path(a.host).read_text()) if a.host else {}
    host = host or {}
    vals = dict(CONFIG_ID=prof_meta["config_stem"], CASCADE="20", CASCADE_VARIANTS="32", PRIOR_FIT_SETS="",
                HELD_OUT="", EXTRA_HELD_OUT="", BLOCKLISTS="")
    vals.update({k: str(v) for k, v in (prof_meta.get("defaults") or {}).items()})
    for key, fname in (prof_meta.get("files") or {}).items():
        target = "BLOCKLISTS" if key == "BLOCKLIST" else key
        vals.setdefault(target, "")
        if not vals.get(target):
            vals[target] = str(Path(a.cfg_dir).resolve() / fname)
    vals["PACKAGE"] = "true" if a.mode == "retrain" else "false"
    if a.mode == "retrain":
        vals.update({k: v for k, v in RETRAIN_PLACEHOLDERS.items()})
    vals.update({str(k): ",".join(map(str, v)) if isinstance(v, list) else str(v)
                 for k, v in (host.get("values") or {}).items()})
    for s in a.set:
        k, _, v = s.partition("=")
        vals[k.strip()] = v.strip()
    missing = sorted(set(re.findall(r"@([A-Z][A-Z0-9_]*)@", (cdir / "ship_base.yaml.in").read_text() + prof_text)) - set(vals))
    if missing:
        raise SystemExit(f"unset placeholders: {missing} (--host FILE or --set KEY=VALUE)")

    def render(text):
        def sub(m):
            k = m.group(1)
            v = vals[k]
            if k in LIST_KEYS:
                items = [x for x in v.split(",") if x.strip()]
                return flow(items, LIST_KEYS[k])
            if k == "PRIOR_FIT_SETS":
                sets = [x for x in v.split(";") if x.strip()]
                return "[" + ", ".join("{name: %s, dirs: %s}" % tuple(yaml.safe_dump(p).strip().split("\n")[0] for p in s.split("=", 1)) for s in sets) + "]"
            return v
        return re.sub(r"@([A-Z][A-Z0-9_]*)@", sub, text)

    base = yaml.safe_load(render((cdir / "ship_base.yaml.in").read_text()))
    prof = yaml.safe_load(render(prof_text))
    cfg = merge(merge(base, prof.get("config") or {}), host.get("config") or {})
    env = cfg.get("runtime", {}).get("env", {})
    for k in [k for k, v in env.items() if v in ("", None)]:
        del env[k]
    if "TW_EXTRA_SHAPES" not in env:
        env.pop("TW_EXTRA_SHAPES_FROM_ROUND", None)
    header = (f"# Rendered by scripts/ship_render_config.py --dtype {a.dtype} --mode {a.mode}.\n"
              f"# Base configs/ship/ship_base.yaml.in + configs/ship/dtype_{a.dtype}.yaml"
              f"{' + host profile ' + a.host if a.host else ''}.\n")
    Path(a.out).write_text(header + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=120))
    from lib import ship as shiplib
    errors, warnings = [], []
    if a.mode == "label":
        import run_orchestrator as ro
        errors, warnings = ro.validate_config(cfg, "full")
    else:
        errors = [p for p in shiplib.recipe_problems(cfg) if "runtime.env" not in p]
        errors += shiplib.host_rule_problems(cfg)
    try:
        _union, rec = shiplib.held_out_union(cfg)
        print(f"held-out union: {rec['n_gemms']} GEMMs ({rec['gemms_sha256'][:16]}) from {len(rec['lists'])} list(s)")
    except shiplib.ShipError as e:
        errors.append(str(e))
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    print(f"{'CFG_OK' if not errors else 'CFG_FAIL'} {a.out}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
