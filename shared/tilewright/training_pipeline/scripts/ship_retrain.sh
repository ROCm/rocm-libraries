#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# The shipping retrain in one command: merge the sources (held-out GEMMs dropped) -> the fixed split tree -> stage05 with
# the recipe's flags (stage05 refuses any other recipe under ship.enabled, and a held-out GEMM or an L2 mismatch) ->
# stage06, which stages the model and writes the complete package (cascade variants, prior, veto, blocklist, index
# fragment, ENABLE.md, MANIFEST.sha256) -> a summary. CPU only.
# Data the planner benched from kernel lists train with their rounds' plans and the config's pseudo-negative options,
# as run_orchestrator.py trains its rounds (lib/ship.py list_training_args): the plans are read from each round's planner
# directory (round_N/stage02, or the one its stage04 recorded), and a config that asks for pseudo-negatives refuses such
# data without them. Data benched without lists, or from lists the planner did not write, add no option.
#
# usage: ship_retrain.sh CONFIG OUT LIBDIR SRC_SPEC [SRC_SPEC ...]
#   CONFIG    a rendered shipping config (scripts/ship_render_config.py)
#   OUT       output directory (merged/, tree/, train/, s06/, package/, logs)
#   LIBDIR    the Tensile library dir holding the config's library stem (the served pool)
#   SRC_SPEC  NAME=DIR | NAME=@LISTFILE | NAME=DIRS.json, optionally :w=<fraction>:minmib=<MiB> (scripts/ship_merge.py),
#             in preference order
# environment:
#   PY              python with torch, lightgbm and this tree's engine module (default: python3)
#   TREE            geo (default) | file:<.../stage04b/splits.json> | dir:<existing tree dir, used as is>
#   MIN_TREE_GEMMS  pruning floor per child (48)
#   DATA            a DIRS.json to train on as is (skips the merge; its GEMMs are still scanned by stage05)
#   KERNELS_FROM    kernels.json / enrich_summary.json source for rewritten dirs (default: the first source's first dir)
#   SEED            stage05's seed (validation split, sampling; default: the config's seed.seed)
#   WORKERS / THREADS / POOLED_THREADS   stage05 parallelism (24 / 2 / 16); NICE (15)
set -u
[ $# -ge 3 ] || { sed -n '2,29p' "$0"; exit 2; }
CFG=$(realpath "$1"); OUT=$2; LIB=$(realpath "$3"); shift 3
TP=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python3}; NICE=${NICE:-15}
TREE=${TREE:-geo}; MIN_TREE_GEMMS=${MIN_TREE_GEMMS:-48}
WORKERS=${WORKERS:-24}; THREADS=${THREADS:-2}; POOLED_THREADS=${POOLED_THREADS:-16}
mkdir -p "$OUT"; OUT=$(realpath "$OUT"); LOG=$OUT/retrain.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
fail() { say "RETRAIN FAILED: $*"; echo "FAILED $(date -u +%FT%TZ): $*" > "$OUT/RETRAIN_VERDICT"; exit 1; }
read -r ARCH STEM LOGIC SHIP CSEED < <($PY - "$CFG" << 'EOF'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])) or {}
h = c.get("hipblaslt") or {}
s = c.get("ship") or {}
print(c.get("arch"), h.get("library_stem"), h.get("logic_name"), bool(s.get("enabled")) and bool(s.get("package", True)),
      (c.get("seed") or {}).get("seed"))
EOF
)
[ "$SHIP" = True ] || fail "$CFG is not a shipping retrain config (ship.enabled, ship.package: render it with --mode retrain)"
SEED=${SEED:-$CSEED}
case $SEED in ''|None|*[!0-9]*) fail "no seed: set seed.seed in $CFG or SEED";; esac
ulimit -n 524288 2>/dev/null || ulimit -n 65536
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
say "ship retrain: config $CFG ($ARCH, $LOGIC), library $LIB, out $OUT, tree $TREE"

# 1. data
if [ -n "${DATA:-}" ]; then
  DIRS=$(realpath "$DATA"); say "data: $DIRS as given (no merge)"
else
  [ $# -ge 1 ] || fail "no source (SRC_SPEC) and no DATA"
  first=${1#*=}; first=${first%%:*}
  case $first in @*) KF=$(head -n 1 "${first#@}");; *.json) KF=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))[0])" "$first");; *) KF=$first;; esac
  KF=${KERNELS_FROM:-$KF}
  say "merge: $# source(s); kernels from $KF"
  nice -n $NICE $PY "$TP/scripts/ship_merge.py" "$OUT/merged" --config "$CFG" --kernels-from "$KF" --src "$@" >> "$LOG" 2>&1 \
    || fail "merge (see $LOG)"
  DIRS=$OUT/merged/DIRS.json
fi
NDIRS=$($PY -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$DIRS")
say "data: $NDIRS dirs"

# 2. tree
case $TREE in
  geo) nice -n $NICE $PY "$TP/scripts/ship_tree.py" geo "$OUT/tree" --min-gemms "$MIN_TREE_GEMMS" --data "$DIRS" >> "$LOG" 2>&1 || fail "tree"; TD=$OUT/tree;;
  file:*) nice -n $NICE $PY "$TP/scripts/ship_tree.py" file "$OUT/tree" --splits "${TREE#file:}" --min-gemms "$MIN_TREE_GEMMS" --data "$DIRS" >> "$LOG" 2>&1 || fail "tree"; TD=$OUT/tree;;
  dir:*) TD=$(realpath "${TREE#dir:}");;
  *) fail "TREE $TREE";;
esac
[ -f "$TD/stage04b/splits.json" ] || fail "no $TD/stage04b/splits.json"
say "tree: $TD ($(tail -n 1 "$LOG" | cut -c1-160))"

# 3. stage05: the recipe, every flag explicit
E=$($PY -c "import json,sys;print(' '.join('--enriched-csv-dir '+d for d in json.load(open(sys.argv[1]))))" "$DIRS")
LISTS=$(cd "$TP" && $PY - "$CFG" "$DIRS" 2>> "$LOG" << 'EOF'
import json, sys
import yaml
from lib import ship as shiplib
cfg = yaml.safe_load(open(sys.argv[1])) or {}
try:
    args, rec = shiplib.list_training_args(cfg, json.load(open(sys.argv[2])))
except shiplib.ShipError as e:
    sys.exit(f"lists: {e}")
other = rec["other_listed_dirs"]
other = f" ({other} dir(s) benched from other plans' lists, trained as benched)" if other else ""
if rec["listed_dirs"]:
    print(f"{rec['listed_dirs']} dir(s) the planner benched from kernel lists{other}, plans from "
          f"{len(rec['planner_dirs'])} planner dir(s)"
          + (f", {len(rec['missing'])} dir(s) without a plan" if rec["missing"] else "") + ": " + " ".join(args))
else:
    print(f"no dir the planner benched from kernel lists{other}: no plan, no pseudo-negative option")
for a in args:
    print(a)
EOF
) || fail "$(tail -n 1 "$LOG")"
{ IFS= read -r LSUM; mapfile -t LARGS; } <<< "$LISTS"
say "lists: $LSUM"
say "stage05: $WORKERS workers x $THREADS threads, pooled threads $POOLED_THREADS, seed $SEED"
( cd "$TP" && TP="$TP" nice -n $NICE $PY stages/stage05_train.py $E --output-dir "$OUT/train" --arch "$ARCH" \
    --config-yaml "$CFG" --hardware-device 0 --library-dir "$LIB" --library-stem "$STEM" --current-round-dir "$TD" \
    --catalog v4p --whitelist none --cascade-k 32 --stage1-recall-weight 0.1 --served-candidates \
    --recipe pooled_ft --pooled-epochs 12 --pooled-batch-gemms 64 --pooled-lr 0.002 --pooled-eval-points 24 \
    --pooled-n-estimators 1000 --pooled-num-leaves 255 --pooled-min-data-in-leaf 50 --lgb-lr 0.05 \
    --fine-tune-epochs 12 --fine-tune-lr 0.001 --batch-gemms 16 --repeat-aggregation median \
    --seed "$SEED" --pooled-seed 0 --validation-frac 0.2 --weight-dtype int8 --pick-measurement warmup \
    --min-cell-gemms 8 --min-base-cell-gemms 8 --train-workers "$WORKERS" --train-threads-per-worker "$THREADS" \
    --pooled-threads "$POOLED_THREADS" --skip-deployed-eval --catastrophe-weight 0 --catastrophe-margin 1.0 \
    ${LARGS[@]+"${LARGS[@]}"} \
  ) > "$OUT/stage05.log" 2>&1 || fail "stage05 (see $OUT/stage05.log: $(grep -E 'ship|held|ERR|err' "$OUT/stage05.log" | tail -n 3 | tr '\n' ' '))"
[ -f "$OUT/train/models.pt" ] && [ -f "$OUT/train/ship_inputs.json" ] || fail "stage05 wrote no models.pt / ship_inputs.json"
say "stage05 done: $(grep -E 'validation|val ' "$OUT/stage05.log" | tail -n 1 | cut -c1-160)"

# 4. stage06: staging + the shipping package
( cd "$TP" && TP="$TP" nice -n $NICE $PY stages/stage06_deploy_weights.py --train-dir "$OUT/train" --config-yaml "$CFG" \
    --out-dir "$OUT/s06" --library-dir "$LIB" --library-stem "$STEM" --weight-dtype int8 ) > "$OUT/stage06.log" 2>&1 \
  || fail "stage06 (see $OUT/stage06.log: $(tail -n 3 "$OUT/stage06.log" | tr '\n' ' '))"
[ -f "$OUT/s06/package/MANIFEST.sha256" ] || fail "stage06 wrote no package"
rm -rf "$OUT/package"; cp -a "$OUT/s06/package" "$OUT/package"
( cd "$OUT/package" && sha256sum -c --quiet MANIFEST.sha256 ) || fail "package manifest"
say "package: $OUT/package (MANIFEST $(sha256sum < "$OUT/package/MANIFEST.sha256" | cut -c1-16))"
( cd "$OUT/package" && cut -c1-16,65- MANIFEST.sha256 ) | tee -a "$LOG"
echo "OK $(date -u +%FT%TZ): $OUT/package MANIFEST $(sha256sum < "$OUT/package/MANIFEST.sha256" | cut -c1-16)" > "$OUT/RETRAIN_VERDICT"
say "RETRAIN OK"
