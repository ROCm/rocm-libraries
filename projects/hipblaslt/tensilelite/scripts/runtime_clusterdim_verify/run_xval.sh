#!/bin/bash
# Four-way cross-check of the multicast masks on one MT and a few ClusterDims:
#   devbuf  develop static [X,Y] kernel, instrumented, debug buffer
#   rtbuf   runtime_clusterdim [-1,-1] kernel, instrumented, debug buffer
#   devgdb  develop static [X,Y] kernel, unmodified, rocgdb breakpoint
#   rtgdb   runtime_clusterdim [-1,-1] kernel, unmodified, rocgdb breakpoint
# Every kernel is launched with hardware cluster X x Y on the same problems.
#
#   ./run_xval.sh [--gpu N] [--mt NAME] [--shapes 2x8,3x5,7x2] [--cpu-only]
#
# --cpu-only stops after generating, instrumenting and assembling (no GPU).
set -euo pipefail
source "$(dirname "$0")/common.sh"

MTNAME=mt16x256_mxf4; SHAPES=2x8,3x5,7x2; GPU_ARG=""; CPU_ONLY=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu) GPU_ARG=$2; shift 2;;
        --mt) MTNAME=$2; shift 2;;
        --shapes) SHAPES=$2; shift 2;;
        --cpu-only) CPU_ONLY=1; shift;;
        *) echo "unknown option $1"; exit 1;;
    esac
done

line=$(grep -E "^$MTNAME *\|" "$HERE/configs.txt") || { echo "no $MTNAME in configs.txt"; exit 1; }
YAML=$(cut -d'|' -f2 <<<"$line" | xargs); EXTRA=$(cut -d'|' -f3 <<<"$line" | xargs)
D=$OUT/xval/$MTNAME
mkdir -p "$D/co" "$D/csv" "$D/log"

gen() {  # worktree outdir extra-flags...
    local tl=$1 out=$2; shift 2
    [[ -f $out/meta.json ]] && return
    [[ $tl != "$DEVELOP_TL" ]] || need_develop
    echo "== generating $(basename "$out") kernels ($tl)"
    set -f
    # shellcheck disable=SC2086
    "$PY" "$HERE/gen_kernels.py" --worktree "$tl" "$@" --shapes "$SHAPES" $EXTRA "$YAMLS/$YAML" "$out" \
        > "$out.gen.log" 2>&1 || { set +f; tail -20 "$out.gen.log"; exit 1; }
    set +f
    grep -E "rejected|differs|generated" "$out.gen.log" || true
}
gen "$DEVELOP_TL" "$D/develop" --static-only
gen "$BRANCH_TL" "$D/branch"

# develop static vs branch runtime: only ClusterDim / names may differ.
"$PY" - "$D" <<'EOF'
import json, sys
d = sys.argv[1]
dev = json.load(open(d + "/develop/states.json"))
rt = json.load(open(d + "/branch/states.json"))["runtime"]
skip = {"ClusterDim", "SolutionNameMin", "KernelNameMin", "SolutionIndex",
        "SolutionName", "KernelName", "codeObjectFile", "BaseName"}
bad = False
for cd, st in dev.items():
    diff = sorted(k for k in set(st) | set(rt) if k not in skip and st.get(k) != rt.get(k))
    if diff:
        bad = True
        print("develop %s vs branch runtime differ in: %s" % (cd, diff))
if bad:
    sys.exit(1)
print("kernel parameters: develop static == branch runtime except ClusterDim")
EOF

read_summary "$D/branch/meta.json"
PROBS=$(problems_xval "$MT0" "$MT1" "$DU")
tr ' ' '\n' <<<"$PROBS" > "$D/problems.txt"

# code objects: instrumented (buf) and unmodified (gdb) for each kernel
declare -A BUFK BUFA BUFO
build_all() {
    local tag=$1 src=$2
    assemble_dump "$src" "$D/co/$tag.buf.co"
    BUFK[$tag]=$KERN; BUFA[$tag]=$KARG; BUFO[$tag]=$KOFF
    "$PY" "$HERE/prep_gdb.py" "$src" "$D/co/$tag.gdb" > /dev/null
}
build_all runtime "$D/branch/runtime.s"
for cd in ${SHAPES//,/ }; do
    build_all "dev_cd$cd" "$D/develop/static_cd$cd.s"
done
echo "built code objects in $D/co (instrumented *.buf.co, unmodified *.gdb.co)"
[[ $CPU_ONLY == 1 ]] && exit 0

pick_gpu "$GPU_ARG"
echo "using GPU $GPU"
build_host

run_buf() {  # tag x y out
    local tag=$1 x=$2 y=$3 out=$4
    ensure_gpu_free
    # shellcheck disable=SC2086
    on_gpu timeout 120 "$HOST" "$D/co/$tag.buf.co" "${BUFK[$tag]}" "${BUFA[$tag]}" "${BUFO[$tag]}" \
        "$THREADS" "$WAVE" "$MT0" "$MT1" "$x" "$y" $PROBS > "$out" 2> "$out.err" \
        || echo "   $(basename "$out"): launcher failed, see $out.err"
}

run_gdb() {  # tag x y out
    local tag=$1 x=$2 y=$3 out=$4 info=$D/co/$1.gdb.json
    local kern karg
    kern=$("$PY" -c "import json; print(json.load(open('$info'))['kernel'])")
    karg=$("$PY" -c "import json; print(json.load(open('$info'))['kernarg'])")
    : > "$out.parts"
    for p in $PROBS; do
        IFS=, read -r M N K G <<<"$p"
        local gx=$(( ( (M + MT0 - 1) / MT0 + x - 1) / x * x ))
        local gy=$(( ( (N + MT1 - 1) / MT1 * G + y - 1) / y * y ))
        local part=$out.$M.$N.$G
        ensure_gpu_free
        RCD_INFO=$info RCD_OUT=$part RCD_PROBLEM="$M,$N,$K,$G,$gx,$gy" on_gpu timeout 300 \
            /opt/rocm/bin/rocgdb -batch -x "$HERE/rcd_gdb.py" --args "$HOST" \
            "$D/co/$tag.gdb.co" "$kern" "$karg" 0 "$THREADS" "$WAVE" "$MT0" "$MT1" "$x" "$y" "$p" \
            > "$D/log/$(basename "$part").log" 2>&1 \
            || echo "   $(basename "$part"): rocgdb failed, see log/$(basename "$part").log"
        echo "$part" >> "$out.parts"
    done
    { echo "M,N,K,GSU,gridX,gridY,wg0,wg1,wg2,wave,mask0,mask1,mask2,ttmp6"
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

"$PY" "$HERE/xval_compare.py" "$D" "$SHAPES" | tee "$D/report.md"
