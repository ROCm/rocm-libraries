# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The shipping recipe (config section `ship`): the guards stage05 runs and
the package stage06 writes.

Guards (stage05, before any training):

  * held-out exclusion: the union of `ship.held_out` (and `audit.held_out`)
    lists (lib/held_out.py). A training GEMM whose exact (M, N, K, batch)
    is in it refuses the run (`enforce_held_out`); a shipping run without a
    list refuses too.
  * L2: the features are computed with the config's `hardware.l2_bytes`; the
    ranker hands the engine HIP's `l2CacheSize`. They must be the same value
    (`ship.hip_l2_bytes`, and every `platform.json` a label run recorded for
    the training data): `check_training_hardware` refuses a mismatch.

Data the planner benched from kernel lists (the retrain,
scripts/ship_retrain.sh): stage05 reads their rounds' plans and the config's
pseudo-negative options, as run_orchestrator.py passes them for its rounds
(`list_training_args`).

Package (stage06, after staging): the model at `ship.cascade_keys` and one
bin per `ship.cascade_variants` width, the first-pass prior sidecar (fit on
the run's own training GEMMs: stage05's validation split of its training
data, full device), the per-cell veto sidecar (from the training labels:
keys whose winner-to-time ratio stays below thr on >= nmin training GEMMs
of a cell; the engine keeps vetoed keys in the first pass's std(E)), the blocklist and
index fragment stage06 staged, ENABLE.md and MANIFEST.sha256
(`build_package`). Sidecars are bound to the model (catalog, spec hash,
trained keys, training data) and serve every cascade variant.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import held_out as holib

PRIOR_FEATURES = (
    "log_tile_fit",
    "log_tile_wave_efficiency",
    "log_k_fit",
    "log_cluster_fill",
    "log_cluster_wave_efficiency",
    "log_tile_area_over_mn",
)
INPUTS_FILE = "ship_inputs.json"
PACKAGE_DIR = "package"
RECORD_FILE = "ship_record.json"


class ShipError(RuntimeError):
    """A shipping-recipe guard or package step refused."""


def section(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    return dict((cfg or {}).get("ship") or {})


def enabled(cfg: Mapping[str, Any]) -> bool:
    return bool(section(cfg).get("enabled"))


def packaging(cfg: Mapping[str, Any]) -> bool:
    """A shipping retrain config: stage05 checks the recipe's flags and
    stage06 writes the package (ship.package; false in a label run's config,
    whose in-run stages train the round models)."""
    return enabled(cfg) and bool(section(cfg).get("package", True))


def _get(d: Mapping[str, Any], dotted: str, default: Any) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return default if cur is None else cur


# ── the recipe: every correction on unless ship.allow_off names it ───────────

# Operand bounds every shipping label run applies (lib/shapes.py
# host_rule_excluded): int32 element and byte offsets.
REQUIRED_HOST_RULES = ("op31", "ob31")


def host_rule_problems(cfg: Mapping[str, Any]) -> List[str]:
    """runtime.env TW_HOST_SHAPE_RULE clauses lib/shapes.py does not know
    (any config: an unknown clause would exclude nothing)."""
    from .shapes import HOST_RULES

    env = (_get(cfg, "runtime.env", {}) or {})
    rules = [x.strip() for x in str(env.get("TW_HOST_SHAPE_RULE", "") or "").split(",") if x.strip()]
    unknown = sorted(set(rules) - set(HOST_RULES))
    if not unknown:
        return []
    return [
        f"runtime.env TW_HOST_SHAPE_RULE: unknown clause(s) {unknown}; known: {list(HOST_RULES)} "
        "(shapes a host must not run are seed.exclude rules of its config)"
    ]


def _allowed(cfg: Mapping[str, Any], name: str) -> bool:
    return name in set(str(x) for x in (section(cfg).get("allow_off") or []))


def recipe_problems(cfg: Mapping[str, Any]) -> List[str]:
    """What a shipping label-run config (run_orchestrator validate_config)
    leaves off; empty without ship.enabled."""
    if not enabled(cfg):
        return []
    out: List[str] = []
    ship = section(cfg)
    hw_l2 = _get(cfg, "hardware.l2_bytes", None)
    hip = ship.get("hip_l2_bytes")
    if hip is None:
        out.append("ship.hip_l2_bytes: HIP's l2CacheSize of the device must be stated")
    if hw_l2 is None or (hip is not None and int(hw_l2) != int(hip)):
        out.append(f"hardware.l2_bytes {hw_l2} must be pinned to ship.hip_l2_bytes {hip} (the L2 the ranker hands the engine)")
    if not held_out_entries(cfg):
        out.append("ship.held_out / audit.held_out: a shipping run names its held-out lists")
    checks = (
        ("whitelist", str(_get(cfg, "train.whitelist", "none")) == "none" and int(_get(cfg, "train.smart_k", 0) or 0) == 0,
         "train.whitelist none, smart_k 0 (cascade over trained keys)"),
        ("recall_weight", float(_get(cfg, "train.stage1_recall_weight", 0) or 0) == 0.1, "train.stage1_recall_weight 0.1"),
        ("trained_key_gate", bool(_get(cfg, "train.trained_key_gate", False)), "train.trained_key_gate true"),
        ("served_candidates", bool(_get(cfg, "train.served_candidates", False)), "train.served_candidates true"),
        ("int8", str(_get(cfg, "deploy.weight_dtype", "")) == "int8", "deploy.weight_dtype int8"),
        ("presplit", float(_get(cfg, "validate.structural_split_min_octaves", 0) or 0) == 0.0,
         "validate.structural_split_min_octaves 0 (the tree starts pre-split)"),
    )
    for name, ok, what in checks:
        if not ok and not _allowed(cfg, name):
            out.append(f"{what} (or name '{name}' in ship.allow_off)")
    env = {str(k): str(v) for k, v in (_get(cfg, "runtime.env", {}) or {}).items()}
    if env.get("TW_BENCH_FLUSH", "true").lower() != "false" and not _allowed(cfg, "icache"):
        out.append("runtime.env TW_BENCH_FLUSH false (icache convention)")
    if int(env.get("HIPBLASLT_ICACHE_ROTATE_COPIES", "0") or 0) <= 0 and not _allowed(cfg, "icache"):
        out.append("runtime.env HIPBLASLT_ICACHE_ROTATE_COPIES > 0 (icache rotation)")
    if env.get("TW_FAULT_RERUN") != "0" and not _allowed(cfg, "fault_stop"):
        out.append("runtime.env TW_FAULT_RERUN 0 (a line whose bench reports a fatal error stops the node, not re-run)")
    rules = set(x.strip() for x in env.get("TW_HOST_SHAPE_RULE", "").split(",") if x.strip())
    missing = [r for r in REQUIRED_HOST_RULES if r not in rules]
    if missing and not _allowed(cfg, "host_rules"):
        out.append(f"runtime.env TW_HOST_SHAPE_RULE lacks {missing}")
    if not env.get("TW_SHAPE_CAPS") and not _allowed(cfg, "caps"):
        out.append("runtime.env TW_SHAPE_CAPS: the analytic caps file of the pool")
    return out


def command_problems(cfg: Mapping[str, Any], args: Any, catalog_name: str) -> List[str]:
    """What a stage05 command under a shipping config leaves off the recipe
    (the retrain's flags are passed on its command line)."""
    if not enabled(cfg):
        return []
    out: List[str] = []
    checks = (
        ("catalog", catalog_name == "v4p", f"--catalog v4p (got {catalog_name})"),
        ("whitelist", str(getattr(args, "whitelist", "none")) == "none", "--whitelist none"),
        ("cascade", (getattr(args, "cascade_k", None) or 0) > 0, "--cascade-k > 0 (cascade over trained keys)"),
        ("recall_weight", float(getattr(args, "stage1_recall_weight", 0) or 0) == 0.1, "--stage1-recall-weight 0.1"),
        ("served_candidates", bool(getattr(args, "served_candidates", False)), "--served-candidates"),
        ("int8", str(getattr(args, "weight_dtype", "")) == "int8", "--weight-dtype int8"),
        ("hinge", float(getattr(args, "catastrophe_weight", 0) or 0) == 0.0, "--catastrophe-weight 0 (the hinge stays off)"),
        ("aggregation", str(getattr(args, "repeat_aggregation", "median")) == "median", "--repeat-aggregation median"),
        ("tree", getattr(args, "current_round_dir", None) is not None, "--current-round-dir (the pre-split tree)"),
        ("pool", getattr(args, "library_stem", None) is not None, "--library-dir / --library-stem (the served pool)"),
    )
    for name, ok, what in checks:
        if not ok and not _allowed(cfg, name):
            out.append(f"{what} (or name '{name}' in ship.allow_off)")
    return out


# ── planner-listed data: their plans and the pseudo-negatives ────────────────

# Must stay the pseudo-negative keys of run_orchestrator.STAGE05_OPTION_KEYS (stage05 --<key with dashes>).
PSEUDO_NEGATIVE_KEYS = ("pseudo_negatives", "unmeasured_samples", "unmeasured_margin", "unmeasured_weight")
SUMMARY_FILE = "enrich_summary.json"


def asks_pseudo_negatives(cfg: Mapping[str, Any]) -> bool:
    """Whether stage05 draws pseudo-negatives under `cfg`: train.pseudo_negatives, else random when
    train.unmeasured_samples asks for some (stage05 default_pseudo_negatives)."""
    mode = _get(cfg, "train.pseudo_negatives", None)
    if mode is None:
        return int(_get(cfg, "train.unmeasured_samples", 0) or 0) > 0
    return str(mode) != "none"


def pseudo_negative_args(cfg: Mapping[str, Any]) -> List[str]:
    """stage05's options of the config's pseudo-negative keys that are set."""
    out: List[str] = []
    for key in PSEUDO_NEGATIVE_KEYS:
        value = _get(cfg, f"train.{key}", None)
        if value is not None:
            out += ["--" + key.replace("_", "-"), str(value)]
    return out


def _summary(d: os.PathLike) -> Dict[str, Any]:
    path = Path(d) / SUMMARY_FILE
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ShipError(f"cannot read {path}: {e}") from None


def _owner_of(d: os.PathLike) -> Optional[Path]:
    """The round (or audit) directory of a training dir: <owner>/stage04 or <owner>/stage04b/train."""
    p = Path(os.path.realpath(str(d)))
    if p.name == "train" and p.parent.name == "stage04b":
        return p.parent.parent
    return p.parent if p.name == "stage04" else None


def planner_plan(summary: Mapping[str, Any]) -> Optional[Path]:
    """The plan a stage04 output was benched from when the planner wrote it (<owner>/stage02/plan.json, stage01b in
    the old layout); None for a bench without a plan or from a plan the planner did not write."""
    from . import run_layout

    plan = summary.get("plan")
    if not plan:
        return None
    p = Path(str(plan))
    if p.name != run_layout.PLAN_FILE or p.parent.name not in (run_layout.PLAN_STAGE, run_layout.LEGACY_PLAN_STAGE):
        return None
    return p


def listed_kernels(d: os.PathLike, summary: Mapping[str, Any]) -> int:
    """The kernels the lists of the data in `d` named (stage04 counts them for the plan entries with a list): its
    summary's count, else, for a stage04b slice (its summary keeps no counts), the count of the stage04 it was cut
    from."""
    counters = summary.get("counters")
    if counters is None:
        owner = _owner_of(d)
        for src in (summary.get("slice_of"), owner / "stage04" if owner is not None else None):
            counters = _summary(src).get("counters") if src else None
            if counters is not None:
                break
    return int((counters or {}).get("listed_kernels") or 0)


def _planner_dirs(d: os.PathLike, plan: Path) -> List[Path]:
    """Where the plans of the data in `d` may be: its owner's planner directory, then the directory of the plan its
    stage04 recorded (a merged copy's summary names the source's)."""
    from . import run_layout

    out: List[Path] = []
    owner = _owner_of(d)
    if owner is not None:
        try:
            out.append(run_layout.plan_dir(owner))
        except ValueError:
            pass
    return out + [plan.parent]


def _replanned_contexts(cfg: Mapping[str, Any]) -> List[Any]:
    """The trained contexts whose re-plans stage05 reads: none without contexts.replan."""
    if not _get(cfg, "contexts.replan", False):
        return []
    from . import contexts as ctxlib

    n_cu = _get(cfg, "hardware.n_cu", None)
    try:
        found = ctxlib.contexts_from_config(cfg, int(n_cu) if n_cu else None)
    except ValueError as e:
        raise ShipError(f"contexts: {e}") from None
    return [c for c in found if not c.holdout]


def list_training_args(cfg: Mapping[str, Any], dirs: Iterable[os.PathLike]) -> Tuple[List[str], Dict[str, Any]]:
    """(the stage05 arguments a retrain on `dirs` adds, a record). For the dirs the planner benched from kernel
    lists (their stage04 read the planner's plan, `planner_plan`, and counted listed kernels, `listed_kernels`), the
    plans run_orchestrator.py passes for its rounds (training_plan_args) from each owner's planner directory
    (`_planner_dirs`): its plan.json, its seed bootstrap's and, with contexts.replan, the trained contexts' re-plans;
    then the config's pseudo-negative options (`pseudo_negative_args`). Dirs benched without lists, or from the lists
    of a plan the planner did not write, add nothing, as the orchestrator attaches no plan to data it did not plan
    (the record counts the latter, `other_listed_dirs`). ShipError when the config asks for pseudo-negatives
    (`asks_pseudo_negatives`) and a planner-listed dir's plans are not found."""
    from .run_layout import PLAN_FILE

    contexts = _replanned_contexts(cfg)
    listed: List[str] = []
    missing: List[str] = []
    other = 0
    planner_dirs: List[Path] = []
    for d in dirs:
        summary = _summary(d)
        if listed_kernels(d, summary) <= 0:
            continue
        plan = planner_plan(summary)
        if plan is None:
            other += 1
            continue
        listed.append(str(d))
        pdir = next((p for p in _planner_dirs(d, plan) if (p / PLAN_FILE).is_file()), None)
        if pdir is None:
            missing.append(str(d))
        elif os.path.realpath(pdir) not in {os.path.realpath(p) for p in planner_dirs}:
            planner_dirs.append(pdir)
    record = {
        "listed_dirs": len(listed),
        "planner_dirs": [str(p) for p in planner_dirs],
        "missing": missing,
        "other_listed_dirs": other,
    }
    if not listed:
        return [], record
    if missing and asks_pseudo_negatives(cfg):
        raise ShipError(
            f"{len(missing)} of {len(listed)} training dir(s) the planner benched from kernel lists have no plan "
            f"(e.g. {missing[0]}): stage05 draws pseudo-negatives only for GEMMs whose plan it reads; keep each "
            f"round's planner directory beside its stage04, or set train.pseudo_negatives none"
        )
    args: List[str] = []
    for pdir in planner_dirs:
        for plan in (pdir / PLAN_FILE, pdir / "seed" / PLAN_FILE):
            if plan.is_file():
                args += ["--plan", str(plan)]
        for ctx in contexts:
            replan = pdir / "contexts" / ctx.label / PLAN_FILE
            if replan.is_file():
                args += ["--context-plan", str(ctx.cu_budget), ctx.schedule, str(replan)]
    return args + pseudo_negative_args(cfg), record


# ── held-out exclusion ───────────────────────────────────────────────────────


def held_out_entries(cfg: Mapping[str, Any]) -> List[str]:
    ship = section(cfg)
    audit = (cfg or {}).get("audit") or {}
    out: List[str] = []
    for e in list(ship.get("held_out") or []) + list(audit.get("held_out") or []):
        if str(e) not in out:
            out.append(str(e))
    return out


def held_out_union(cfg: Mapping[str, Any]) -> Tuple[frozenset, Dict[str, Any]]:
    """(the union of the config's held-out lists, its record). ShipError when
    a list cannot be read, or when a shipping config names none."""
    entries = held_out_entries(cfg)
    if not entries and enabled(cfg):
        raise ShipError(
            "ship.enabled needs held-out lists (ship.held_out or audit.held_out): "
            "a shipping model is trained with its held-out GEMMs left out"
        )
    lists, errors = holib.read_all(entries)
    if errors:
        raise ShipError("held-out lists: " + "; ".join(errors))
    union = frozenset().union(*[ho.gemms for ho in lists]) if lists else frozenset()
    record = {
        "lists": [ho.record() for ho in lists],
        "n_gemms": len(union),
        "gemms_sha256": holib.gemms_digest(union),
    }
    return union, record


def gemm_shape(g: Mapping[str, Any]) -> Tuple[int, int, int, int]:
    return (int(g["m"]), int(g["n"]), int(g["k"]), int(g.get("batch_count") or 1))


def held_out_hits(gemms: Iterable[Mapping[str, Any]], union: frozenset) -> List[Tuple[int, int, int, int]]:
    return sorted({gemm_shape(g) for g in gemms if gemm_shape(g) in union})


def enforce_held_out(
    cfg: Mapping[str, Any], gemms: Sequence[Mapping[str, Any]], where: str
) -> Dict[str, Any]:
    """Refuse (ShipError) when any of `gemms` is held out; else the record:
    the union's digest and the scan (GEMMs and distinct shapes scanned, 0 hits)."""
    union, record = held_out_union(cfg)
    hits = held_out_hits(gemms, union)
    record.update(
        scanned_gemms=len(gemms),
        scanned_shapes=len({gemm_shape(g) for g in gemms}),
        hits=len(hits),
        where=where,
    )
    if hits:
        raise ShipError(
            f"{where}: {len(hits)} training GEMM shape(s) are held out "
            f"(union {record['gemms_sha256'][:16]}), e.g. {hits[:5]}: remove them "
            f"from the training data (scripts/ship_merge.py drops them)"
        )
    return record


# ── L2: the trained features read the L2 the ranker hands the engine ────────


def platform_files(dirs: Iterable[os.PathLike], depth: int = 4) -> List[Path]:
    """The platform.json files a label run wrote above each of `dirs`
    (round_N/stage04 -> the run directory), each once."""
    found: List[Path] = []
    seen = set()
    for d in dirs:
        p = Path(os.path.realpath(str(d)))
        for _ in range(depth):
            f = p / "platform.json"
            if f.is_file():
                if f not in seen:
                    seen.add(f)
                    found.append(f)
                break
            if p.parent == p:
                break
            p = p.parent
    return found


def check_training_hardware(
    cfg: Mapping[str, Any], hardware: Any, arch: str, dirs: Iterable[os.PathLike]
) -> Dict[str, Any]:
    """The training hardware record, or ShipError when the L2 the features
    read is not HIP's l2CacheSize (what the ranker hands the engine)."""
    ship = section(cfg)
    l2 = int(hardware.l2_bytes)
    hip = ship.get("hip_l2_bytes")
    record: Dict[str, Any] = {
        "arch": str(arch),
        "n_cu": int(hardware.n_cu),
        "lds_bytes": int(hardware.lds_bytes),
        "l2_bytes": l2,
        "hip_l2_bytes": hip,
        "platform_files": [],
    }
    if hip is None:
        raise ShipError(
            "ship.hip_l2_bytes is not set: a shipping run states HIP's l2CacheSize "
            "of its device, the L2 the ranker hands the engine"
        )
    if l2 != int(hip):
        raise ShipError(
            f"hardware.l2_bytes {l2} differs from HIP's l2CacheSize {hip}: the "
            f"model would be trained on L2 features it is never served with"
        )
    bad = []
    for f in platform_files(dirs):
        try:
            dv = json.loads(f.read_text()).get("device_values") or {}
        except (OSError, ValueError):
            continue
        # Each source of the device values (HIP first) may record an L2 size.
        values = {str(src): v.get("l2_bytes") for src, v in dv.items() if isinstance(v, Mapping)}
        seen = values.get("hip")
        if seen is None:
            seen = next((v for v in values.values() if v is not None), None)
        record["platform_files"].append({"file": str(f), "l2_bytes": values})
        if seen is not None and int(seen) != l2:
            bad.append(f"{f}: {seen}")
    if bad:
        raise ShipError(
            f"the label runs recorded another L2 than hardware.l2_bytes {l2}: " + "; ".join(bad[:5])
        )
    return record


# ── first-pass prior: dump, fit, sidecar ─────────────────────────────────────


def split_unit(seed: int, g: Mapping[str, Any]) -> float:
    from . import evaluate as ev

    key = "|".join(str(v) for v in ev.gemm_key(g))
    h = hashlib.sha256(f"{int(seed)}|{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64)


def feats6(M, N, K, B, mtm, mtn, du, cdx, cdy, ncu):
    L = lambda x: np.log(np.maximum(x, 1e-9))  # noqa: E731
    tm, tn = -(-M // mtm), -(-N // mtn)
    tiles = tm * tn * B
    weff = tiles / (np.ceil(tiles / ncu) * ncu)
    fit = (M / (tm * mtm)) * (N / (tn * mtn))
    I = -(-K // du)
    kfit = K / (I * du)
    size = cdx * cdy
    blocks = (-(-tm // cdx)) * (-(-tn // cdy)) * B
    fill = tiles / (blocks * size)
    slots = np.maximum(ncu // size, 1)
    cweff = blocks / (np.ceil(blocks / slots) * slots)
    return np.stack([L(fit), L(weff), L(kfit), L(fill), L(cweff), L(mtm * mtn) - math.log(M * N + 1.0)], 1)


def model_bytes_cascade0(train_dir: Path, arch: str, consts: Any) -> Tuple[bytes, bytes]:
    """(the bundle packed int8 at cascade 0, the same with the interaction
    output layer zeroed: the embedding term E of every config)."""
    import torch

    from . import mlrec

    b = torch.load(str(Path(train_dir) / "models.pt"), map_location="cpu", weights_only=True)
    b = dict(b, serving=dict(b.get("serving") or {}, cascade_keys=0))
    data = mlrec.write_model(b, None, arch, consts, "int8")
    eb = mlrec.bundle_from_model(mlrec.read_model(data))
    for e in eb["models"].values():
        sd = e["state_dict"]
        for t in ("inter_mlp.2.weight", "inter_mlp.2.bias"):
            sd[t] = np.zeros_like(np.asarray(sd[t], dtype=np.float32))
    return data, mlrec.write_model(eb, None, arch, consts, "fp32")


def dump_rows(
    *,
    s05: Any,
    cfg: Mapping[str, Any],
    arch: str,
    libdir: str,
    stem: str,
    s_bytes: bytes,
    e_bytes: bytes,
    sets: Sequence[Tuple[str, Sequence[str]]],
    val_seed: Optional[int],
    val_frac: float,
    excl_only: bool,
    max_gemms: int = 0,
    say=print,
) -> List[Dict[str, Any]]:
    """The prior's fit rows: per GEMM of each set, every scored config's full
    score S (cascade 0) and embedding term E, its pick cost (warm-up
    valuation) and the six prior terms of each key's first config."""
    from . import evaluate as ev
    from . import features as fs
    from . import hardware as hwlib
    from . import mlrec
    from .correctness import Blocklist, config_blocklist

    tw = ev.tilewright_module()
    hw_dev = hwlib.evaluation_hardware(cfg, 0)
    bl = config_blocklist(cfg) or Blocklist()
    library = ev.library_pool(libdir, stem, cfg, 0, blocklist=bl)
    identity = ev.library_identity(libdir, stem, cfg, 0)
    header = mlrec.read_header(s_bytes)
    try:
        spec = fs.parse_attribute_spec(header.get("attribute_spec"))
    except Exception:  # noqa: BLE001
        spec = header.get("attribute_spec")
    out: List[Dict[str, Any]] = []
    for name, dirs in sets:
        dirs = list(dirs)
        cells, _stats = s05.load_enriched_chunks(
            dirs if len(dirs) > 1 else dirs[0], True, None, identity, aggregation="median", blocklist=bl
        )
        gemms = [g for gs in cells.values() for g in gs]
        if val_seed is not None:
            gemms = [g for g in gemms if split_unit(val_seed, g) < val_frac]
        if excl_only:
            gemms = [g for g in gemms if not g.get("cu_budget") and str(g.get("schedule") or "default") == "default"]
        if max_gemms and len(gemms) > max_gemms:
            rng = np.random.default_rng(12345)
            gemms = [gemms[i] for i in sorted(rng.choice(len(gemms), max_gemms, replace=False))]
        pools = ev.pools_for(gemms, library)
        guards = ev.serves_kernel_guards(header)
        served = {k: ev.served_pool(p, guards) for k, p in pools.items()}
        psets = {nm: ev.PoolSet(tw, ev.load_model_bytes(b, tw), served, hw_dev) for nm, b in (("S", s_bytes), ("E", e_bytes))}
        hw = ev.make_hardware(tw, hw_dev)
        say(f"prior dump {name}: {len(gemms)} GEMMs from {len(dirs)} dir(s)")
        for g in gemms:
            key = ev.pool_key(g)
            pool = served.get(key) or []
            css = {nm: ps.candidate_set(key) for nm, ps in psets.items()}
            if css["S"] is None:
                continue
            po = ev.make_problem(tw, fs.problem_kwargs_from_row(g))
            ctx = ev.make_context(tw, ev.context_of(g))
            sc = {
                nm: {int(x.config_index): float(x.score) for x in cs.rank(po, hw, 1, ctx) if x.scored}
                for nm, cs in css.items()
            }
            timed, screened = ev.measurements(g)
            if not timed:
                continue
            idx = np.array(sorted(sc["S"]))
            if len(idx) == 0:
                continue
            S = np.array([sc["S"][i] for i in idx])
            E = np.array([sc["E"].get(i, -np.inf) for i in idx])
            ent = [pool[i] for i in idx]
            sid = np.array([int(e["sol_idx_global"]) for e in ent])
            vk = [fs.view_key_hash(fs.v3_view_key(e, e.get("attributes"), spec)) for e in ent]
            keys: Dict[int, int] = {}
            ckey = np.array([keys.setdefault(v, len(keys)) for v in vk])
            nk = len(keys)
            kfirst = np.full(nk, 1 << 40)
            kc = np.zeros(nk, int)
            for c, kk in enumerate(ckey):
                if idx[c] < kfirst[kk]:
                    kfirst[kk] = idx[c]
                    kc[kk] = c
            runs = np.zeros(len(idx), bool)
            cost = np.full(len(idx), np.nan)
            for c, s in enumerate(sid):
                r, cst, _miss = ev.pick_cost(int(s), timed, screened, g.get("listed"), "warmup", g.get("rebench"), None)
                runs[c] = bool(r)
                cost[c] = np.nan if cst is None else float(cst)
            winner = min(timed.values())

            def attrs(e, n, d):
                return int((e.get("attributes") or {}).get(n, d) or d)

            M, N, K, B = int(g["m"]), int(g["n"]), int(g["k"]), int(g["batch_count"])
            ncu = int(g.get("cu_budget") or 0) or int(hw_dev.n_cu)
            mtm = np.array([int(ent[c]["mt_m"]) for c in kc])
            mtn = np.array([int(ent[c]["mt_n"]) for c in kc])
            du = np.array([max(int(ent[c]["mt_k"]), 1) for c in kc])
            cdx = np.array([max(attrs(ent[c], "cluster_dim_x", 1), 1) for c in kc])
            cdy = np.array([max(attrs(ent[c], "cluster_dim_y", 1), 1) for c in kc])
            kcost = np.full(nk, np.inf)
            for c, kk in enumerate(ckey):
                if runs[c] and np.isfinite(cost[c]):
                    kcost[kk] = min(kcost[kk], cost[c])
            finite = np.isfinite(E[kc])
            out.append(
                dict(
                    set=name, m=M, n=N, k=K, b=B, cu=int(g.get("cu_budget") or 0), winner=winner, idx=idx, sid=sid,
                    S=S, E=E, ckey=ckey, kfirst=kfirst, kc=kc, kE=E[kc], runs=runs, cost=cost, kcost=kcost,
                    F6=feats6(M, N, K, B, mtm, mtn, du, cdx, cdy, ncu),
                    sdE=float(np.std(E[kc][finite])) if finite.any() else 1.0,
                )
            )
    return out


def fit_prior(rows: Sequence[Mapping[str, Any]], iters: int = 400, lr: float = 0.2, l2: float = 1e-3) -> Dict[str, Any]:
    """Fit the prior: softmax over each GEMM's measured keys of E/std(E) + F.w
    against the trainer's targets (alpha 12, tolerance 0.01); Adam, `iters`
    iterations, `lr`, l2 `l2`."""
    beta2 = 1.0 - 1e-3
    xs = []
    for g in rows:
        meas = np.isfinite(g["kcost"])
        if meas.sum() < 2 or not np.isfinite(g["kE"]).all():
            continue
        kb = int(np.argmin(np.where(meas, g["kcost"], np.inf)))
        lrat = np.log(g["kcost"] / g["kcost"][kb])
        y = np.exp(-12.0 * np.maximum(lrat - 0.01, 0.0))
        y[~meas] = 0.0
        xs.append(dict(E=g["kE"] / max(g["sdE"], 1e-9), F=g["F6"], meas=meas, y=y / y.sum()))
    if not xs:
        raise ShipError("prior fit: no GEMM with two measured keys in the fit sets")
    ww = np.zeros(6)
    m = np.zeros(6)
    v = np.zeros(6)
    for it in range(1, iters + 1):
        grad = -l2 * ww
        for x in xs:
            mm = x["meas"]
            s = x["E"][mm] + x["F"][mm] @ ww
            s = s - s.max()
            p = np.exp(s)
            p /= p.sum()
            grad += x["F"][mm].T @ (x["y"][mm] - p)
        grad /= len(xs)
        m = 0.9 * m + 0.1 * grad
        v = beta2 * v + 0.001 * grad ** 2
        ww += lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - beta2 ** it)) + 1e-8)
    return {"features": list(PRIOR_FEATURES), "weights": [float(x) for x in ww], "n_gemms": len(xs)}


def binding_lines(header: Mapping[str, Any]) -> List[str]:
    prov = header.get("provenance") or {}
    return [
        f"catalog {header['feature_catalog_hash']}",
        f"spec_hash {header['feature_spec_hash']}",
        f"trained_keys {len(header.get('trained_view_keys') or [])}",
        f"training_data {prov.get('training_data_hash')}",
    ]


def prior_text(header: Mapping[str, Any], weights: Mapping[str, Any]) -> str:
    lines = [
        "# tilewright first-pass prior: weights of the six generic terms, fit on the model's training-validation",
        "# GEMMs (full device); the cascade keeps candidates by E + std(E) * sum(weight * term).",
        "tilewright_first_pass_prior 1",
        *binding_lines(header),
        "scale std_e 1",
    ]
    lines += [f"weight {n} {v!r}" for n, v in zip(weights["features"], weights["weights"])]
    return "\n".join(lines) + "\n"


# ── per-cell veto from the training labels ───────────────────────────────────


def build_veto(
    *,
    s05: Any,
    cfg: Mapping[str, Any],
    dirs: Sequence[str],
    tree_dir: Optional[str],
    catalog_name: str,
    libdir: str,
    stem: str,
    thr: float,
    nmin: int,
    val_frac: float,
    seed: int,
    say=print,
) -> Dict[str, Any]:
    """The per-cell veto: the training folders loaded as stage05 loads them,
    served candidates, stage05's validation split of each cell left out; a
    view key measured on >= nmin training GEMMs of a cell (every context)
    whose winner-to-time ratio stays below thr on all of them is vetoed in
    that cell."""
    from . import bank_pool
    from . import evaluate as ev
    from . import features as fs
    from . import subcells as sc
    from .correctness import config_blocklist

    spec = fs.parse_attribute_spec(cfg["train"]["attribute_spec"])
    catalog = fs.Catalog(catalog_name, spec)
    tree = sc.load_split_tree([], tree_dir) if tree_dir else None
    identity = ev.library_identity(libdir, stem, cfg, 0)
    blocklist = config_blocklist(cfg)
    lib_pool = bank_pool.config_pool(cfg, libdir, stem, 0)
    cells, stats = s05.load_enriched_chunks(
        list(dirs), True, tree, identity, aggregation="median", blocklist=blocklist,
        pool_indices=lib_pool.indices, layouts=False, devices=False,
    )
    all_gemms = [g for gs in cells.values() for g in gs]
    library = ev.pool_from_kernels(lib_pool.kernels)
    pools = ev.pools_for(all_gemms, library)
    ev.order_candidates_by_pool(all_gemms, pools)
    s05.served_candidates(all_gemms, pools, s05.served_key_of(catalog, False))
    hash_of = {int(e["sol_idx_global"]): fs.view_key_hash(fs.v3_view_key(e, e.get("attributes"), spec)) for e in library}
    best: Dict[str, Dict[int, float]] = collections.defaultdict(dict)
    count: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    n_train = n_val = 0
    for leaf, gs in cells.items():
        train, val = s05.split_validation(gs, val_frac, seed)
        n_train += len(train)
        n_val += len(val)
        for g in train:
            win = s05.target_winner_us(g)
            seen: Dict[int, float] = {}
            for c in g["candidates"]:
                h = hash_of.get(int(c["sol_idx_global"]))
                if h is None:
                    continue
                e = win / float(c["us"])
                seen[h] = max(seen.get(h, 0.0), e)
            for h, e in seen.items():
                count[leaf][h] += 1
                if e > best[leaf].get(h, 0.0):
                    best[leaf][h] = e
    veto = {}
    for leaf in sorted(cells):
        v = sorted(h for h, n in count[leaf].items() if n >= nmin and best[leaf][h] < thr)
        if v:
            veto[leaf] = v
    sizes = [len(v) for v in veto.values()]
    say(f"veto thr {thr} nmin {nmin}: {sum(sizes)} (cell, key) pairs over {len(veto)} of {len(cells)} cells "
        f"from {n_train} training GEMMs ({n_val} validation GEMMs left out)")
    return {
        "rule": {"thr": thr, "nmin": nmin, "val_frac": val_frac, "seed": seed},
        "stats": {"gemms": len(all_gemms), "train": n_train, "val": n_val, "cells": len(cells), "pairs": int(sum(sizes)),
                  "rows_total": stats.get("rows_total")},
        "cells": {leaf: [int(h).to_bytes(8, "big").hex() for h in v] for leaf, v in veto.items()},
    }


def veto_text(header: Mapping[str, Any], model_labels: Iterable[str], veto: Mapping[str, Any]) -> str:
    labels = set(model_labels)
    missing = sorted(set(veto["cells"]) - labels)
    if missing:
        raise ShipError(f"veto cells not in the model: {missing[:5]}")
    lines = [
        "# tilewright cell veto: per cell, the view keys of the candidates that were never close to the best on enough",
        "# of the model's own training GEMMs of that cell; no ranking reaching the cell offers them.",
        "tilewright_cell_veto 1",
        *binding_lines(header),
    ]
    for label in sorted(veto["cells"]):
        lines.append("cell " + label + " " + " ".join(veto["cells"][label]))
    return "\n".join(lines) + "\n"


# ── the package ──────────────────────────────────────────────────────────────


def sha256_file(path: os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(pkg: Path) -> str:
    lines = []
    for p in sorted(pkg.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            lines.append(f"{sha256_file(p)}  {p.relative_to(pkg).as_posix()}")
    text = "\n".join(lines) + "\n"
    (pkg / "MANIFEST.sha256").write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def verify_manifest(pkg: Path) -> List[str]:
    bad = []
    for line in (pkg / "MANIFEST.sha256").read_text().splitlines():
        h, rel = line.split(None, 1)
        p = pkg / rel
        if not p.is_file() or sha256_file(p) != h:
            bad.append(rel)
    return bad


def enable_text(logic_name: str, cascade: int, variants: Sequence[int], int8_rows: bool, record: Mapping[str, Any]) -> str:
    l2 = record["training_hardware"]["l2_bytes"]
    env = "TENSILE_USE_TILEWRIGHT=1 TENSILE_TILEWRIGHT_PRIOR=1 TENSILE_TILEWRIGHT_VETO=1"
    if int8_rows:
        env += " TENSILE_TILEWRIGHT_INT8_ROWS=1"
    var = ", ".join(f"variant_c{k}/" for k in variants) or "none"
    return f"""# Enable this package

Library side: an engine build whose ranker hands the model HIP's L2 size, then, next to the gfx1250 library files:
`{logic_name}.tilewright.bin`, `.blocklist`, `.prior`, `.veto` and the index fragment's row.

Variables: `{env}`.
- `TENSILE_TILEWRIGHT_INT8_ROWS=1`: int8 first-pass rows (the cascade's first pass reads int8 item rows; kept keys are
  scored from the fp32 rows). Part of the shipping recipe; off it ranks with fp32 rows.
- The cascade width is in the bin's header: the main bin is cascade {cascade}; other widths: {var} (same sidecars).

`TILEWRIGHT_DIAG=1` must print, once per library load: `first_pass_prior=... features=6`, `cell_veto=... cells=...`,
{'`first_pass_rows=int8`, ' if int8_rows else ''}`FIRST_PASS_PRIOR keys=... valid=1` and
`engine_hardware: ... l2_bytes={l2}` (the L2 the model was trained with). Any `could not be used`, `cell_veto none`
or `first_pass_prior none` line means the run is not ranking with this package.

Before a GPU run is valued, its picks are checked against this package's offline replay: a run whose engine_hardware
L2 differs from {l2}, or whose picks the replay does not reproduce, is not ranking with this package.
"""


def build_package(
    *,
    s05: Any,
    cfg: Mapping[str, Any],
    train_dir: Path,
    out_dir: Path,
    staging: Path,
    arch: str,
    stem: str,
    logic_name: str,
    library_dir: Optional[Path],
    pack: Any,
    say=print,
) -> Dict[str, Any]:
    """Write out_dir/package (see the module docstring); `pack(cascade)` packs
    the deployed bundle at that cascade width exactly as stage06 packs its
    staged file. ShipError on a refusal; returns the record written as
    package/ship_record.json."""
    from . import hardware as hwlib
    from . import mlrec

    ship = section(cfg)
    train_dir = Path(train_dir)
    inputs_path = train_dir / INPUTS_FILE
    if not inputs_path.is_file():
        raise ShipError(f"{inputs_path} is missing: train with a stage05 of this tree under a shipping config")
    inputs = json.loads(inputs_path.read_text())
    if inputs.get("seed") is None:
        raise ShipError(f"{inputs_path} has no seed: train with a stage05 of this tree under a shipping config")
    seed = int(inputs["seed"])
    libdir = str(library_dir or inputs.get("library_dir") or "")
    if not libdir:
        raise ShipError("no library dir for the package's pool (--library-dir)")
    consts = hwlib.arch_constants(arch)
    pkg = Path(out_dir) / PACKAGE_DIR
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)

    cascade = int(ship.get("cascade_keys") or 32)
    variants = [int(k) for k in (ship.get("cascade_variants") or []) if int(k) != cascade]
    main = pack(cascade)
    header = mlrec.read_header(main)
    parsed = mlrec.read_model(main)
    labels = [c["label"] for c in parsed["cells"]]
    bin_name = f"{logic_name}.tilewright.bin"
    (pkg / bin_name).write_bytes(main)
    staged_bins = sorted(staging.rglob(bin_name))
    same_as_staged = None
    if staged_bins:
        staged = staged_bins[0].read_bytes()
        hs = mlrec.read_header(staged)
        if int((hs.get("serving") or {}).get("cascade_keys") or 0) == cascade:
            same_as_staged = staged == main
            if not same_as_staged:
                raise ShipError("the package's bin differs from the staged file at the same cascade width")
    for name in (f"{logic_name}.tilewright.blocklist", "tilewright_index.fragment", "INSTALL.md"):
        found = sorted(staging.rglob(name))
        if found:
            shutil.copy(found[0], pkg / name)

    record: Dict[str, Any] = {
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "config_id": cfg.get("config_id"),
        "logic_name": logic_name,
        "library_stem": stem,
        "train_dir": str(train_dir),
        "feature_catalog_hash": header["feature_catalog_hash"],
        "feature_spec_hash": f"{header['feature_spec_hash']}",
        "training_data_hash": (header.get("provenance") or {}).get("training_data_hash"),
        "n_cells": len(labels),
        "n_splits": len(parsed["splits"]),
        "cascade_keys": cascade,
        "cascade_variants": variants,
        "int8_rows": bool(ship.get("int8_rows", True)),
        "training_hardware": inputs.get("training_hardware"),
        "held_out": inputs.get("held_out"),
        "staged_bin_equal": same_as_staged,
    }
    s_bytes, e_bytes = model_bytes_cascade0(train_dir, arch, consts)
    if ship.get("prior", {}).get("enabled", True):
        pr = dict(ship.get("prior") or {})
        sets = [(s["name"], s["dirs"]) for s in (pr.get("fit_sets") or [])] or [("val", inputs["enriched_csv_dir"])]
        sets = [(n, _expand_dirs(d)) for n, d in sets]
        rows = dump_rows(
            s05=s05, cfg=cfg, arch=arch, libdir=libdir, stem=stem, s_bytes=s_bytes, e_bytes=e_bytes, sets=sets,
            val_seed=int(pr.get("val_seed", seed)),
            val_frac=float(pr.get("val_frac", inputs.get("validation_frac", 0.2))),
            excl_only=bool(pr.get("full_device_only", True)), max_gemms=int(pr.get("max_gemms", 0)), say=say,
        )
        weights = fit_prior(rows, int(pr.get("iters", 400)), float(pr.get("lr", 0.2)), float(pr.get("l2", 1e-3)))
        weights["fit_sets"] = [{"name": n, "dirs": len(d)} for n, d in sets]
        (pkg / f"{logic_name}.tilewright.prior").write_text(prior_text(header, weights))
        record["prior"] = weights
        say("prior: " + ", ".join(f"{n} {w:+.4f}" for n, w in zip(weights["features"], weights["weights"]))
            + f" ({weights['n_gemms']} GEMMs)")
    if ship.get("veto", {}).get("enabled", True):
        vt = dict(ship.get("veto") or {})
        veto = build_veto(
            s05=s05, cfg=cfg, dirs=inputs["enriched_csv_dir"], tree_dir=inputs.get("current_round_dir"),
            catalog_name=inputs["catalog"], libdir=libdir, stem=stem, thr=float(vt.get("thr", 0.5)),
            nmin=int(vt.get("nmin", 8)), val_frac=float(inputs.get("validation_frac", 0.2)),
            seed=seed, say=say,
        )
        (pkg / f"{logic_name}.tilewright.veto").write_text(veto_text(header, labels, veto))
        record["veto"] = {"rule": veto["rule"], "stats": veto["stats"]}
    for k in variants:
        vd = pkg / f"variant_c{k}"
        vd.mkdir()
        (vd / bin_name).write_bytes(pack(k))
        for name in (f"{logic_name}.tilewright.blocklist", f"{logic_name}.tilewright.prior",
                     f"{logic_name}.tilewright.veto", "tilewright_index.fragment"):
            if (pkg / name).is_file():
                shutil.copy(pkg / name, vd / name)
    import yaml

    (pkg / "ship_config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(dict(cfg), default=str)), sort_keys=False))
    (pkg / "ENABLE.md").write_text(enable_text(logic_name, cascade, variants, record["int8_rows"], record))
    (pkg / RECORD_FILE).write_text(json.dumps(record, indent=1, default=str) + "\n")
    record["manifest_sha256"] = write_manifest(pkg)
    bad = verify_manifest(pkg)
    if bad:
        raise ShipError(f"package manifest does not verify: {bad[:5]}")
    say(f"package {pkg}: cascade {cascade}, variants {variants}, MANIFEST {record['manifest_sha256'][:16]}")
    return record


def _expand_dirs(d: Any) -> List[str]:
    """A list of dirs, '@file' (one dir per line) or a DIRS.json path."""
    if isinstance(d, str) and d.startswith("@"):
        return [l.strip() for l in open(d[1:]) if l.strip()]
    if isinstance(d, str) and d.endswith(".json"):
        return [str(x) for x in json.load(open(d))]
    if isinstance(d, str):
        return [d]
    return [str(x) for x in d]


def write_inputs(path: Path, doc: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(doc, indent=1, default=str) + "\n")
