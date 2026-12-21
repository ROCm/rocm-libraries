#!/bin/bash
# ClusterAIDRemap with runtime ClusterDim: the branch [-1,-1] kernel vs the
# untouched develop static ClusterDim kernels, ClusterAIDMapping = -2, read on
# the GPU from SGPRs at label_WGM (instrument_aid.py debug buffer).
#
#   ./run_aid.sh [--gpu N] [--regen] [--cpu-only]
#
# Per MT config (aid_configs.txt):
#   1. gen_kernels.py: develop static_cd{X}x{Y}.s, branch runtime.s, same parameters.
#   2. instrument_aid.py + clang/ld.lld.
#   3. mcast_host (RCD_AID=1): for every X x Y, launch develop [X,Y] and runtime with
#      hardware cluster X x Y over the same problems and WGM values.
#   4. aid_compare.py: reference model, permutation, static vs runtime.
set -euo pipefail
source "$(dirname "$0")/common.sh"
WORK=$OUT/aid_work
# every shape the host may pick: x * y from 2 to 16 except 1x16 / 16x1
SHAPES=$(for x in $(seq 1 15); do for y in $(seq 1 15); do
    if (( x * y >= 2 && x * y <= 16 )); then echo -n "${x}x${y},"; fi; done; done)
SHAPES=${SHAPES%,}
export INSTRUMENT=instrument_aid.py

GPU_ARG=""; REGEN=0; CPU_ONLY=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu) GPU_ARG=$2; shift 2;;
        --regen) REGEN=1; shift;;
        --cpu-only) CPU_ONLY=1; shift;;
        *) echo "unknown option $1"; exit 1;;
    esac
done

# Cluster grids Cx x Cy cover both split choices (M <= N and M > N), bands longer and
# shorter than an AID's part, and Nc % 8 != 0 (the AID boundary B inside a line); the
# tile grid is padded inside the last cluster column. A padded cluster column
# ((2*cs+1) tiles) is remapped too; GSU 2 takes the skip path.
problems_aid() {  # mt0 mt1 k cs ck
    local mt0=$1 mt1=$2 k=$3 cs=$4 ck=$5 out=()
    for g in 2x4 4x2 1x8 8x1 4x4 3x8 8x3 2x12 6x4 3x5 5x3 7x2 3x3 1x5; do
        local gx=${g%x*} gy=${g#*x}
        for wgm in 1 2 3 -2 -3 5; do
            out+=("$((gx*cs*mt0 - 3)),$((gy*ck*mt1)),$k,1,$wgm")
        done
    done
    for wgm in 1 2; do
        out+=("$((3*cs*mt0)),$((5*ck*mt1)),$k,1,$wgm")
        out+=("$(((2*cs+1)*mt0)),$((4*ck*mt1)),$k,1,$wgm")
        out+=("$((2*cs*mt0)),$((4*ck*mt1)),$k,2,$wgm")
    done
    echo "${out[@]}"
}

prepare_config() {
    local name=$1 yaml=$2 extra=$3 d=$WORK/$1
    if [[ $REGEN == 1 || ! -f $d/meta.json ]]; then
        need_develop
        rm -rf "$d" "$d.develop" "$d.branch"
        echo "== [$name] generating kernels from $yaml $extra"
        set -f
        # shellcheck disable=SC2086
        "$PY" "$HERE/gen_kernels.py" --worktree "$DEVELOP_TL" --static-only "$YAMLS/$yaml" "$d.develop" \
            $extra --shapes $SHAPES > "$d.develop.gen.log" 2>&1 || { set +f; tail -20 "$d.develop.gen.log"; exit 1; }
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
if rt.get("ClusterAIDMapping") != -2:
    sys.exit("runtime kernel has ClusterAIDMapping %s" % rt.get("ClusterAIDMapping"))
EOF
    fi
    read_summary "$d/meta.json"
    mkdir -p "$d/co" "$d/csv"
    rm -f "$d/problems.txt"
    assemble_dump "$d/runtime.s" "$d/co/runtime.co"
    [[ $KREMAP == 1 ]] || { echo "runtime kernel has no ClusterAIDRemap"; exit 1; }
    for s in "$d"/static_cd*.s; do
        local cd; cd=$(basename "$s" .s); cd=${cd#static_}
        local x=${cd#cd}; x=${x%x*}; local y=${cd##*x}
        assemble_dump "$s" "$d/co/static_$cd.co"
        echo "$cd $KERN $KARG $KOFF $KREMAP" >> "$d/co/static.list.tmp"
        tr ' ' '\n' <<<"$(problems_aid "$MT0" "$MT1" "$DU" "$x" "$y")" > "$d/problems_$cd.txt"
    done
    mv "$d/co/static.list.tmp" "$d/co/static.list"
    touch "$d/problems.txt"
}

launch() {  # co kern karg koff x y out
    ensure_gpu_free
    local probs; probs=$(tr '\n' ' ' < "$WORK/$NAME/problems_cd$5x$6.txt")
    # shellcheck disable=SC2086
    RCD_AID=1 on_gpu timeout 120 "$HOST" "$1" "$2" "$3" "$4" "$THREADS" "$WAVE" "$MT0" "$MT1" "$5" "$6" $probs \
        > "$7" 2> "$7.err" || echo "   $(basename "$7"): launcher failed, see $7.err"
}

mkdir -p "$WORK"
NAMES=()
while IFS='|' read -r -u 3 name yaml extra; do
    name=$(xargs <<<"$name"); yaml=$(xargs <<<"$yaml"); extra=$(xargs <<<"$extra")
    [[ -z $name || $name == \#* ]] && continue
    prepare_config "$name" "$yaml" "$extra"
    NAMES+=("$name")
done 3< "$HERE/aid_configs.txt"
[[ $CPU_ONLY == 1 ]] && { echo "CPU-only: kernels and code objects ready"; exit 0; }

pick_gpu "$GPU_ARG"
echo "using GPU $GPU"
build_host
for NAME in "${NAMES[@]}"; do
    d=$WORK/$NAME
    read_summary "$d/meta.json"
    assemble_dump "$d/runtime.s" "$d/co/runtime.co"; RK=$KERN; RA=$KARG; RO=$KOFF
    echo "== [$NAME] MT ${MT0}x${MT1}"
    t0=$SECONDS
    while read -r cd kern karg koff _remap; do
        x=${cd#cd}; x=${x%x*}; y=${cd##*x}
        launch "$d/co/static_$cd.co" "$kern" "$karg" "$koff" "$x" "$y" "$d/csv/static_$cd.csv"
        launch "$d/co/runtime.co" "$RK" "$RA" "$RO" "$x" "$y" "$d/csv/runtime_$cd.csv"
    done < "$d/co/static.list"
    echo "   done in $((SECONDS - t0))s"
done
"$PY" "$HERE/aid_compare.py" "$WORK" | tee "$WORK/report.md"
