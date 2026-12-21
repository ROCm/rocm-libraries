# Shared by the run_*.sh scripts.
#
# Environment:
#   DEVELOP_TL   tensilelite dir of an unmodified develop worktree (the static
#                ClusterDim reference kernels are generated from it)
#   BRANCH_TL    tensilelite dir with runtime ClusterDim (default: this checkout)
#   RCD_WORKDIR  generated kernels, code objects, CSVs and reports
#                (default: /tmp/rcd_verify_$USER; several GB for the full sweeps)
#   PY           python with the tensilelite requirements (default: $BRANCH_TL/.venv)
#   RCD_BATCH    batches per launch (default 1); mcast_host reads it, the compare
#                scripts read it from the batch column
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BRANCH_TL=${BRANCH_TL:-$(cd "$HERE/../.." && pwd)}
DEVELOP_TL=${DEVELOP_TL:-}
YAMLS=${YAMLS:-$BRANCH_TL/tensilelite/Utilities/tensile_generator/perf_yamls/gfx1250}
PY=${PY:-$BRANCH_TL/.venv/bin/python}
LLVM=/opt/rocm/llvm/bin
OUT=${RCD_WORKDIR:-/tmp/rcd_verify_$USER}
mkdir -p "$OUT"
HOST=$OUT/mcast_host
GPU_FILE=$OUT/.gpu
EXCLUDED_GPUS=" 0 "

need_develop() {
    [[ -n $DEVELOP_TL && -d $DEVELOP_TL/tensilelite ]] \
        || { echo "set DEVELOP_TL to the tensilelite dir of an unmodified develop worktree"; exit 1; }
}

# Inside `gpu-guard run --profile --gpu N` (run_verify.sh sets RCD_IN_GUARD=N) the
# guard already holds GPU N for us alone and exports ROCR_VISIBLE_DEVICES; the
# checks below would see our own reservation as busy, so they are skipped.
IN_GUARD=${RCD_IN_GUARD:-}

gpu_is_free() {
    [[ $EXCLUDED_GPUS != *" $1 "* ]] || return 1
    gpu-guard status "$1" 2>/dev/null | awk -v g="$1" '$1==g {exit ($2=="free") ? 0 : 1}' || return 1
    amd-smi process -g "$1" 2>/dev/null | grep -q "No running processes" || return 1
}

# One GPU for every step: the first choice is saved in .gpu and reused; if it
# is busy later the run aborts instead of moving to another GPU.
pick_gpu() {
    if [[ -n $IN_GUARD ]]; then GPU=$IN_GUARD; return; fi
    local want=${1:-}
    [[ -z $want && -f $GPU_FILE ]] && want=$(cat "$GPU_FILE")
    if [[ -n $want ]]; then
        gpu_is_free "$want" || { echo "GPU $want is excluded or busy, aborting"; exit 1; }
        GPU=$want
    else
        GPU=""
        for g in $(gpu-guard status | awk 'NR>1 {print $1}'); do
            if gpu_is_free "$g"; then GPU=$g; break; fi
        done
        [[ -n $GPU ]] || { echo "no free GPU (GPU 0 excluded)"; exit 1; }
    fi
    echo "$GPU" > "$GPU_FILE"
}

ensure_gpu_free() {
    [[ -n $IN_GUARD ]] && return
    gpu_is_free "$GPU" || { echo "GPU $GPU became busy, aborting"; exit 1; }
}

on_gpu() {  # command... -> runs pinned to $GPU
    if [[ -n $IN_GUARD ]]; then
        GPU_GUARD_NOTTY=abort "$@"
    else
        ROCR_VISIBLE_DEVICES=$GPU HIP_VISIBLE_DEVICES=0 GPU_GUARD_NOTTY=abort "$@"
    fi
}

build_host() {
    if [[ ! -x $HOST || $HERE/mcast_host.cpp -nt $HOST ]]; then
        /opt/rocm/bin/hipcc -O2 -g -o "$HOST" "$HERE/mcast_host.cpp"
    fi
}

# instrumented code object; sets KERN KARG KOFF (and KREMAP with INSTRUMENT=instrument_aid.py);
# INSTRUMENT_ARGS go to the instrument script
assemble_dump() {  # src.s out.co
    local s=$1 co=$2 tmp=${2%.co} info
    # shellcheck disable=SC2086
    info=$("$PY" "$HERE/${INSTRUMENT:-instrument.py}" ${INSTRUMENT_ARGS:-} "$s" "$tmp.dump.s")
    KREMAP=$(sed -nE 's/.*remap=([01]).*/\1/p' <<<"$info")
    "$LLVM/clang" -x assembler --target=amdgcn-amd-amdhsa -mcode-object-version=5 \
        -Xclangas -target-feature -Xclangas +real-true16 \
        -mcpu=gfx1250 -mno-wavefrontsize64 -c "$tmp.dump.s" -o "$tmp.o"
    "$LLVM/ld.lld" -shared "$tmp.o" -o "$co"
    KERN=$(sed -E 's/^kernel=(\S+).*/\1/' <<<"$info")
    KARG=$(sed -E 's/.*kernarg=([0-9]+).*/\1/' <<<"$info")
    KOFF=$(sed -E 's/.*dump_offset=([0-9]+).*/\1/' <<<"$info")
}

# sets MT0 MT1 DU THREADS WAVE from a meta.json
read_summary() {
    read -r MT0 MT1 DU THREADS WAVE < <("$PY" -c "
import json; s = json.load(open('$1'))['summary']
print(s['MT0'], s['MT1'], s['DepthU'], s['threads'], s['wavefront'])")
}

problems_full() {  # mt0 mt1 k
    local mt0=$1 mt1=$2 k=$3 out=()
    for m in $mt0 $((3*mt0)) $((5*mt0+1)) $((8*mt0)) $((16*mt0+1)); do
        for n in $mt1 $((7*mt1)) $((9*mt1+5)) $((16*mt1)); do
            for gsu in 1 2 3; do out+=("$m,$n,$k,$gsu"); done
        done
    done
    echo "${out[@]}"
}

problems_xval() {  # mt0 mt1 k: few problems, partial clusters in x and y, GSU 1..3
    local mt0=$1 mt1=$2 k=$3
    echo "$mt0,$mt1,$k,1 $((5*mt0+1)),$((3*mt1+5)),$k,1 $((3*mt0)),$((2*mt1)),$k,2 $((7*mt0+3)),$mt1,$k,3"
}
