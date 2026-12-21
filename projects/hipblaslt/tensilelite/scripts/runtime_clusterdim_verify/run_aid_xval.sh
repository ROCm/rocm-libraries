#!/bin/bash
# Four-way cross-check of ClusterAIDRemap on one MT and a few ClusterDims:
#   devbuf  develop static [X,Y] kernel, instrument_aid.py, debug buffer
#   rtbuf   runtime_clusterdim [-1,-1] kernel, instrument_aid.py, debug buffer
#   devgdb  develop static [X,Y] kernel, unmodified, rocgdb breakpoints
#   rtgdb   runtime_clusterdim [-1,-1] kernel, unmodified, rocgdb breakpoints
# Every kernel is launched with hardware cluster X x Y on the same problems and
# WGM values. Kernels come from run_aid.sh --cpu-only (aid_work/<MT>).
#
#   ./run_aid_xval.sh [--gpu N] [--mt NAME] [--shapes 2x8,4x4,3x5] [--cpu-only]
set -euo pipefail
source "$(dirname "$0")/common.sh"
export INSTRUMENT=instrument_aid.py

MTNAME=mt256x256_f8; SHAPES=2x8,4x4,3x5; GPU_ARG=""; CPU_ONLY=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu) GPU_ARG=$2; shift 2;;
        --mt) MTNAME=$2; shift 2;;
        --shapes) SHAPES=$2; shift 2;;
        --cpu-only) CPU_ONLY=1; shift;;
        *) echo "unknown option $1"; exit 1;;
    esac
done

SRC=$OUT/aid_work/$MTNAME
[[ -f $SRC/meta.json ]] || { echo "run ./run_aid.sh --cpu-only first"; exit 1; }
D=$OUT/aid_xval/$MTNAME
mkdir -p "$D/co" "$D/csv" "$D/log"
cp "$SRC/meta.json" "$D/"
read_summary "$D/meta.json"

# a few problems per shape: each split choice, short and long WGM bands, Nc = 15,
# a padded cluster column and the GSU 2 skip path
problems_xval_aid() {  # mt0 mt1 k cs ck
    local mt0=$1 mt1=$2 k=$3 cs=$4 ck=$5
    echo "$((2*cs*mt0 - 3)),$((4*ck*mt1)),$k,1,1 $((4*cs*mt0 - 3)),$((2*ck*mt1)),$k,1,3" \
         "$((8*cs*mt0 - 3)),$((1*ck*mt1)),$k,1,-2 $((1*cs*mt0 - 3)),$((8*ck*mt1)),$k,1,2" \
         "$((3*cs*mt0 - 3)),$((8*ck*mt1)),$k,1,-3 $((4*cs*mt0 - 3)),$((4*ck*mt1)),$k,1,5" \
         "$((3*cs*mt0)),$((5*ck*mt1)),$k,1,1 $(((2*cs+1)*mt0)),$((4*ck*mt1)),$k,1,2" \
         "$((2*cs*mt0)),$((4*ck*mt1)),$k,2,1"
}

declare -A BUFK BUFA BUFO
build_all() {  # tag src
    local tag=$1 src=$2
    assemble_dump "$src" "$D/co/$tag.buf.co"
    BUFK[$tag]=$KERN; BUFA[$tag]=$KARG; BUFO[$tag]=$KOFF
    echo "   $tag: remap=$KREMAP gdb $("$PY" "$HERE/prep_gdb_aid.py" "$src" "$D/co/$tag.gdb")"
}
build_all runtime "$SRC/runtime.s"
for cd in ${SHAPES//,/ }; do
    x=${cd%x*}; y=${cd#*x}
    build_all "dev_cd$cd" "$SRC/static_cd$cd.s"
    tr ' ' '\n' <<<"$(problems_xval_aid "$MT0" "$MT1" "$DU" "$x" "$y")" > "$D/problems_cd$cd.txt"
done
echo "built code objects in $D/co (instrumented *.buf.co, unmodified *.gdb.co)"
[[ $CPU_ONLY == 1 ]] && exit 0

pick_gpu "$GPU_ARG"
echo "using GPU $GPU"
build_host

run_buf() {  # tag x y out
    local tag=$1 x=$2 y=$3 out=$4 probs
    probs=$(tr '\n' ' ' < "$D/problems_cd${x}x$y.txt")
    ensure_gpu_free
    # shellcheck disable=SC2086
    RCD_AID=1 on_gpu timeout 120 "$HOST" "$D/co/$tag.buf.co" "${BUFK[$tag]}" "${BUFA[$tag]}" \
        "${BUFO[$tag]}" "$THREADS" "$WAVE" "$MT0" "$MT1" "$x" "$y" $probs > "$out" 2> "$out.err" \
        || echo "   $(basename "$out"): launcher failed, see $out.err"
}

run_gdb() {  # tag x y out
    local tag=$1 x=$2 y=$3 out=$4 info=$D/co/$1.gdb.json kern karg
    kern=$("$PY" -c "import json; print(json.load(open('$info'))['kernel'])")
    karg=$("$PY" -c "import json; print(json.load(open('$info'))['kernarg'])")
    : > "$out.parts"
    while read -r p; do
        IFS=, read -r M N K G W <<<"$p"
        local gx=$(( ( (M + MT0 - 1) / MT0 + x - 1) / x * x ))
        local gy=$(( ( (N + MT1 - 1) / MT1 * G + y - 1) / y * y ))
        local part=$out.$M.$N.$G.$W
        ensure_gpu_free
        RCD_AID=1 RCD_INFO=$info RCD_OUT=$part RCD_PROBLEM="$M,$N,$K,$G,$W,$gx,$gy" on_gpu timeout 600 \
            /opt/rocm/bin/rocgdb -batch -x "$HERE/rcd_gdb_aid.py" --args "$HOST" \
            "$D/co/$tag.gdb.co" "$kern" "$karg" 0 "$THREADS" "$WAVE" "$MT0" "$MT1" "$x" "$y" "$p" \
            > "$D/log/$(basename "$part").log" 2>&1 \
            || echo "   $(basename "$part"): rocgdb failed, see log/$(basename "$part").log"
        echo "$part" >> "$out.parts"
    done < "$D/problems_cd${x}x$y.txt"
    { echo "M,N,K,GSU,WGM,gridX,gridY,wg0,wg1,wg2,wave,aidmsg,ttmp7,ttmp9,ttmp6"
      while read -r part; do [[ -f $part ]] && tail -n +2 "$part"; done < "$out.parts"; } > "$out"
}

for cd in ${SHAPES//,/ }; do
    x=${cd%x*}; y=${cd#*x}
    echo "== cluster ${x}x${y}"
    t0=$SECONDS; run_buf "dev_cd$cd" "$x" "$y" "$D/csv/devbuf_cd$cd.csv"; echo "   devbuf  $((SECONDS - t0))s"
    t0=$SECONDS; run_buf runtime "$x" "$y" "$D/csv/rtbuf_cd$cd.csv";     echo "   rtbuf   $((SECONDS - t0))s"
    t0=$SECONDS; run_gdb "dev_cd$cd" "$x" "$y" "$D/csv/devgdb_cd$cd.csv"; echo "   devgdb  $((SECONDS - t0))s"
    t0=$SECONDS; run_gdb runtime "$x" "$y" "$D/csv/rtgdb_cd$cd.csv";     echo "   rtgdb   $((SECONDS - t0))s"
done

"$PY" "$HERE/aid_xval_compare.py" "$D" "$SHAPES" | tee "$D/report.md"
