#!/bin/bash
# Full sweep: multicast masks of the runtime_clusterdim [-1,-1] kernel vs the
# untouched develop static ClusterDim kernels, read on the GPU from SGPRs
# (debug buffer). Run only after run_xval.sh passes.
#
#   ./run_all.sh [--gpu N] [--only NAME[,NAME]] [--shapes 2x8,4x4] [--regen] [--cpu-only]
#
# Per MT config (configs.txt):
#   1. gen_kernels.py: develop static_cd{X}x{Y}.s for every accepted ClusterDim,
#      branch runtime.s (AID off, GL2 prefetch off, non-persistent).
#   2. instrument.py + clang/ld.lld.
#   3. mcast_host: for every X x Y, launch develop [X,Y] and runtime kernels with
#      hardware cluster X x Y over the same 60 problems.
#   4. compare.py: static vs runtime records must be identical.
set -euo pipefail
source "$(dirname "$0")/common.sh"
WORK=$OUT/work

GPU_ARG=""; ONLY=""; SHAPES=""; REGEN=0; CPU_ONLY=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu) GPU_ARG=$2; shift 2;;
        --only) ONLY=$2; shift 2;;
        --shapes) SHAPES=$2; shift 2;;
        --regen) REGEN=1; shift;;
        --cpu-only) CPU_ONLY=1; shift;;
        *) echo "unknown option $1"; exit 1;;
    esac
done

prepare_config() {
    local name=$1 yaml=$2 extra=$3 d=$WORK/$1
    if [[ $REGEN == 1 || ! -f $d/meta.json ]]; then
        need_develop
        rm -rf "$d" "$d.develop"
        echo "== [$name] generating kernels from $yaml $extra"
        set -f
        # shellcheck disable=SC2086
        "$PY" "$HERE/gen_kernels.py" --worktree "$DEVELOP_TL" --static-only "$YAMLS/$yaml" "$d.develop" \
            $extra ${SHAPES:+--shapes $SHAPES} > "$d.develop.gen.log" 2>&1 || { set +f; tail -20 "$d.develop.gen.log"; exit 1; }
        # shellcheck disable=SC2086
        "$PY" "$HERE/gen_kernels.py" --worktree "$BRANCH_TL" "$YAMLS/$yaml" "$d.branch" \
            $extra --shapes 2x8 > "$d.branch.gen.log" 2>&1 || { set +f; tail -20 "$d.branch.gen.log"; exit 1; }
        set +f
        mkdir -p "$d"
        cp "$d.develop"/static_cd*.s "$d/"
        cp "$d.branch/runtime.s" "$d/"
        "$PY" - "$d" <<'EOF'
import json, sys
d = sys.argv[1]
dev = json.load(open(d + ".develop/meta.json"))
br = json.load(open(d + ".branch/meta.json"))
devStates = json.load(open(d + ".develop/states.json"))
rt = json.load(open(d + ".branch/states.json"))["runtime"]
skip = {"ClusterDim", "SolutionNameMin", "KernelNameMin", "SolutionIndex",
        "SolutionName", "KernelName", "codeObjectFile", "BaseName"}
mismatch = {cd: sorted(k for k in set(st) | set(rt) if k not in skip and st.get(k) != rt.get(k))
            for cd, st in devStates.items()}
mismatch = {k: v for k, v in mismatch.items() if v}
meta = dict(br, static=dev["static"], rejected=dev["rejected"], stateMismatch=mismatch)
json.dump(meta, open(d + "/meta.json", "w"), indent=1)
print("   %d develop static kernels, %d rejected %s" % (len(dev["static"]), len(dev["rejected"]), dev["rejected"]))
if mismatch:
    sys.exit("develop static vs branch runtime parameters differ: %s" % mismatch)
EOF
    fi
    read_summary "$d/meta.json"
    PROBS=$(problems_full "$MT0" "$MT1" "$DU")
    tr ' ' '\n' <<<"$PROBS" > "$d/problems.txt"
    mkdir -p "$d/co" "$d/csv"
    assemble_dump "$d/runtime.s" "$d/co/runtime.co"
    RK=$KERN; RA=$KARG; RO=$KOFF
    for s in "$d"/static_cd*.s; do
        local cd; cd=$(basename "$s" .s); cd=${cd#static_}
        assemble_dump "$s" "$d/co/static_$cd.co"
        echo "$cd $KERN $KARG $KOFF" >> "$d/co/static.list.tmp"
    done
    mv "$d/co/static.list.tmp" "$d/co/static.list"
}

launch() {  # co kern karg koff x y out
    ensure_gpu_free
    # shellcheck disable=SC2086
    on_gpu timeout 120 "$HOST" "$1" "$2" "$3" "$4" "$THREADS" "$WAVE" "$MT0" "$MT1" "$5" "$6" $PROBS \
        > "$7" 2> "$7.err" || echo "   $(basename "$7"): launcher failed, see $7.err"
}

run_config() {
    local name=$1 d=$WORK/$1
    read_summary "$d/meta.json"
    PROBS=$(problems_full "$MT0" "$MT1" "$DU")
    echo "== [$name] MT ${MT0}x${MT1}"
    local t0=$SECONDS
    while read -r cd kern karg koff; do
        local x=${cd#cd}; x=${x%x*}; local y=${cd##*x}
        launch "$d/co/static_$cd.co" "$kern" "$karg" "$koff" "$x" "$y" "$d/csv/static_$cd.csv"
        launch "$d/co/runtime.co" "$RK" "$RA" "$RO" "$x" "$y" "$d/csv/runtime_$cd.csv"
    done < "$d/co/static.list"
    echo "   done in $((SECONDS - t0))s"
}

mkdir -p "$WORK"
NAMES=()
while IFS='|' read -r -u 3 name yaml extra; do
    name=$(xargs <<<"$name"); yaml=$(xargs <<<"$yaml"); extra=$(xargs <<<"$extra")
    [[ -z $name || $name == \#* ]] && continue
    if [[ -n $ONLY && ",$ONLY," != *",$name,"* ]]; then continue; fi
    prepare_config "$name" "$yaml" "$extra"
    NAMES+=("$name")
done 3< "$HERE/configs.txt"
[[ $CPU_ONLY == 1 ]] && { echo "CPU-only: kernels and code objects ready"; exit 0; }

pick_gpu "$GPU_ARG"
echo "using GPU $GPU"
build_host
for name in "${NAMES[@]}"; do
    d=$WORK/$name
    assemble_dump "$d/runtime.s" "$d/co/runtime.co"; RK=$KERN; RA=$KARG; RO=$KOFF
    run_config "$name"
done
"$PY" "$HERE/compare.py" "$WORK" | tee "$WORK/report.md"
