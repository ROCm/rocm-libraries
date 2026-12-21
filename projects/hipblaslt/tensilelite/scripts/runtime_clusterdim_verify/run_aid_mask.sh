#!/bin/bash
# Multicast masks after ClusterAIDRemap: the branch [-1,-1] kernel vs the
# untouched develop static ClusterDim kernels, ClusterAIDMapping = -2, read on
# the GPU at label_TDMInitA (instrument_aid.py --masks debug buffer). The
# multicast sweep (run_all.sh) runs with the remap off, and run_aid.sh dumps
# no masks, so this is the only check of the masks recomputed for the remapped
# cluster position.
#
#   ./run_aid_mask.sh [--gpu N] [--cpu-only]
#
# Reuses the kernels and problems of run_aid.sh --cpu-only (aid_work/<MT>):
#   1. instrument_aid.py --masks + clang/ld.lld.
#   2. mcast_host (RCD_AID=1 RCD_AID_MASKS=1): for every X x Y, launch develop [X,Y]
#      and runtime with hardware cluster X x Y over the same problems and WGM values.
#   3. aid_mask_compare.py: count, hw, remapped tiles, static vs runtime masks.
set -euo pipefail
source "$(dirname "$0")/common.sh"
SRC_WORK=$OUT/aid_work
WORK=$OUT/aid_mask_work
export INSTRUMENT=instrument_aid.py INSTRUMENT_ARGS=--masks

GPU_ARG=""; CPU_ONLY=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu) GPU_ARG=$2; shift 2;;
        --cpu-only) CPU_ONLY=1; shift;;
        *) echo "unknown option $1"; exit 1;;
    esac
done

prepare_config() {
    local name=$1 src=$SRC_WORK/$1 d=$WORK/$1
    [[ -f $src/meta.json && -f $src/co/static.list ]] || { echo "run ./run_aid.sh --cpu-only first"; exit 1; }
    rm -rf "$d"
    mkdir -p "$d/co" "$d/csv"
    cp "$src/meta.json" "$src"/problems_cd*.txt "$d/"
    assemble_dump "$src/runtime.s" "$d/co/runtime.co"
    [[ $KREMAP == 1 ]] || { echo "runtime kernel has no ClusterAIDRemap"; exit 1; }
    echo "runtime $KERN $KARG $KOFF $KREMAP" > "$d/co/runtime.info"
    while read -r cd _; do
        assemble_dump "$src/static_$cd.s" "$d/co/static_$cd.co"
        echo "$cd $KERN $KARG $KOFF $KREMAP" >> "$d/co/static.list"
    done < "$src/co/static.list"
    echo "== [$name] $(wc -l < "$d/co/static.list") static kernels instrumented"
}

launch() {  # co kern karg koff x y out
    ensure_gpu_free
    local probs; probs=$(tr '\n' ' ' < "$WORK/$NAME/problems_cd$5x$6.txt")
    # shellcheck disable=SC2086
    RCD_AID=1 RCD_AID_MASKS=1 on_gpu timeout 120 "$HOST" "$1" "$2" "$3" "$4" "$THREADS" "$WAVE" \
        "$MT0" "$MT1" "$5" "$6" $probs > "$7" 2> "$7.err" \
        || echo "   $(basename "$7"): launcher failed, see $7.err"
}

mkdir -p "$WORK"
NAMES=()
while IFS='|' read -r -u 3 name _; do
    name=$(xargs <<<"$name")
    [[ -z $name || $name == \#* ]] && continue
    prepare_config "$name"
    NAMES+=("$name")
done 3< "$HERE/aid_configs.txt"
[[ $CPU_ONLY == 1 ]] && { echo "CPU-only: code objects ready"; exit 0; }

pick_gpu "$GPU_ARG"
echo "using GPU $GPU"
build_host
for NAME in "${NAMES[@]}"; do
    d=$WORK/$NAME
    read_summary "$d/meta.json"
    read -r _ RK RA RO _ < "$d/co/runtime.info"
    echo "== [$NAME] MT ${MT0}x${MT1}"
    t0=$SECONDS
    while read -r cd kern karg koff _remap; do
        x=${cd#cd}; x=${x%x*}; y=${cd##*x}
        launch "$d/co/static_$cd.co" "$kern" "$karg" "$koff" "$x" "$y" "$d/csv/static_$cd.csv"
        launch "$d/co/runtime.co" "$RK" "$RA" "$RO" "$x" "$y" "$d/csv/runtime_$cd.csv"
    done < "$d/co/static.list"
    echo "   done in $((SECONDS - t0))s"
done
"$PY" "$HERE/aid_mask_compare.py" "$WORK" | tee "$WORK/report.md"
