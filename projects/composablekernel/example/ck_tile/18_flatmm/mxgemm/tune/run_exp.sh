#!/bin/bash
# MX MoE tuning runs: pull the experimental branch, rebuild if the commit changed, run a job on a
# fully free GPU partition pair, keep the results by commit.
#
#   run_exp.sh [options] JOB [job options]
#
# JOB
#   build                 pull and build only
#   check                 gtest, the persistent layer in 60 configurations, plan-helper picks
#   sweep [sweep.py opts] time the plans (sweep.py --help), then score them (score_plans.py)
#   layer [example opts]  one run of the example, e.g.: layer -experts=8 -TopK=2 -hidden=4096
#                         -inter=7168 -NumTokens=4 -combine=atomic -persistent=1
# options
#   --no-pull     run the checked-out commit        --no-build   use the existing build as is
#   --rebuild     build even if the commit is built  --gpu N      use HIP device N (no auto-pick)
#   --tag NAME    add NAME to the result directory   --fg         check/sweep in the foreground
#
# check and sweep run detached (setsid; an ssh drop does not stop them); the script prints how to
# follow them. Results: $OUT_BASE/<date>_<commit>_<job>[_<tag>]/ with meta.txt.
# Paths (environment overrides): SRC (git checkout of rocm-libraries; default: the first that
# exists of /home/jefyang/moe_tmp/ck_moe_src, /root/ck_moe_src), BUILD
# (/home/jefyang/moe_tmp/ck_moe_exp_build), OUT_BASE (/home/jefyang/moe_tmp/exp), BRANCH, ARCH, JOBS,
# REF (reference sweep for score_plans.py --ref; default /home/jefyang/moe_tmp/packet_f19-17/reference_256cu).
set -euo pipefail
BASE=/home/jefyang/moe_tmp
BRANCH=${BRANCH:-users/jefyang/ck/moe_mxfp4_exp}
BUILD=${BUILD:-$BASE/ck_moe_exp_build}
OUT_BASE=${OUT_BASE:-$BASE/exp}
ARCH=${ARCH:-gfx1250}
JOBS=${JOBS:-32}
REF=${REF:-$BASE/packet_f19-17/reference_256cu}
REL=projects/composablekernel/example/ck_tile/18_flatmm/mxgemm/tune
if [ -z "${SRC:-}" ]; then
  for d in $BASE/ck_moe_src /root/ck_moe_src; do [ -d "$d/.git" ] && { SRC=$d; break; }; done
fi
[ -n "${SRC:-}" ] || { echo "no checkout found: set SRC, or clone with the packet's build.sh"; exit 1; }

pull=1 build=1 rebuild=0 gpu=auto tag="" fg=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-pull) pull=0 ;; --no-build) build=0 ;; --rebuild) rebuild=1 ;; --fg) fg=1 ;;
    --gpu) gpu=$2; shift ;; --tag) tag=$2; shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) break ;;
  esac; shift
done
job=${1:-}; [ -n "$job" ] && shift || { sed -n '2,26p' "$0"; exit 1; }

# 1. Pull, then run the pulled copy of this script (it may have changed).
if [ $pull = 1 ] && [ -z "${RUN_EXP_PULLED:-}" ]; then
  if ! git -C "$SRC" diff --quiet HEAD -- projects/composablekernel; then
    echo "local changes in $SRC/projects/composablekernel: commit or drop them, or use --no-pull"; exit 1
  fi
  git -C "$SRC" fetch -q origin "$BRANCH"
  git -C "$SRC" checkout -q --detach FETCH_HEAD
  args=(); [ $build = 0 ] && args+=(--no-build); [ $rebuild = 1 ] && args+=(--rebuild)
  [ $fg = 1 ] && args+=(--fg); [ "$gpu" != auto ] && args+=(--gpu "$gpu"); [ -n "$tag" ] && args+=(--tag "$tag")
  RUN_EXP_PULLED=1 SRC=$SRC exec bash "$SRC/$REL/run_exp.sh" --no-pull "${args[@]}" "$job" "$@"
fi
commit=$(git -C "$SRC" rev-parse --short=11 HEAD)
echo "== $SRC at $commit ($(git -C "$SRC" log -1 --format=%s | cut -c1-70))"

# 2. Build when the commit changed (or --rebuild).
EX=$BUILD/bin/tile_example_mx_moe_flatmm; TEST=$BUILD/bin/test_tile_mx_moe_flatmm
targets="tile_example_mx_moe_flatmm"; [ "$job" = check ] && targets="$targets test_tile_mx_moe_flatmm"
if [ $build = 1 ]; then
  stamp=$BUILD/.built_commit
  need=$rebuild
  for t in $targets; do [ -x "$BUILD/bin/$t" ] || need=1; done
  [ "$(cat "$stamp" 2>/dev/null)" = "$commit" ] || need=1
  if [ $need = 1 ]; then
    [ -f "$BUILD/CMakeCache.txt" ] || cmake -S "$SRC/projects/composablekernel" -B "$BUILD" \
        -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
        -DGPU_TARGETS="$ARCH" -DCMAKE_BUILD_TYPE=Release > "$BUILD.cmake.log" 2>&1 \
      || { echo "cmake failed: $BUILD.cmake.log"; exit 1; }
    echo "== building $targets (log: $BUILD.make.log)"
    make -C "$BUILD" -j"$JOBS" $targets > "$BUILD.make.log" 2>&1 \
      || { grep -m5 -E 'error' "$BUILD.make.log"; echo "build failed: $BUILD.make.log"; exit 1; }
    echo "$commit" > "$stamp"
  else
    echo "== build is at $commit already"
  fi
fi
[ "$job" = build ] && exit 0
[ -x "$EX" ] || { echo "$EX missing: build first"; exit 1; }
built=$(cat "$BUILD/.built_commit" 2>/dev/null || echo unknown)
[ "$built" = "$commit" ] || echo "warning: the build is at $built, the checkout at $commit"

# 3. Result directory and metadata.
out=$OUT_BASE/$(date +%Y%m%d_%H%M%S)_${built}_$job${tag:+_$tag}
mkdir -p "$out"
# CUs of the first GPU agent (rocminfo lists the CPU agents first).
cus=$( (rocminfo 2>/dev/null || true) | awk '/Device Type:/ {gpu = ($3 == "GPU")}
                                            gpu && /Compute Unit:/ && !d {print $NF; d = 1}')
cus=${cus:-0}
{ echo "commit $built"; echo "branch $BRANCH"; echo "date $(date -Is)"; echo "job $job $*"
  echo "hip $(/opt/rocm/bin/hipconfig --version 2>/dev/null)"; echo "cus $cus"; } > "$out/meta.txt"
TUNE=$SRC/$REL

pick_gpu() {
  if [ "$gpu" != auto ]; then echo "$gpu"; else python3 "$TUNE/gpu_pick.py" "$@"; fi
}

run_detached() {  # run_detached <log> <command...>: detached unless --fg; prints how to follow
  local logf=$1; shift
  if [ $fg = 1 ]; then "$@" 2>&1 | tee "$logf"; return; fi
  setsid -f bash -c 'echo $$ > "$0"; "$@"' "$out/pid" "$@" > "$logf" 2>&1 < /dev/null
  sleep 1
  echo "== running detached (pid $(cat "$out/pid")); results in $out"
  echo "   follow: tail --pid=$(cat "$out/pid") -f $logf"
  echo "   stop:   kill $(cat "$out/pid")"
}

case "$job" in
  layer)
    g=$(pick_gpu --samples 2 --interval 3) || { echo "no free GPU pair (use --gpu N)"; exit 1; }
    echo "== HIP $g: $EX -gemm_kind=layer $*"
    HIP_VISIBLE_DEVICES=$g "$EX" -gemm_kind=layer "$@" 2>&1 | tee "$out/layer.log"
    ;;
  sweep)
    # Resident grid of the persistent kernel: CUs x its workgroups per CU (3 on gfx1250; GRID overrides).
    grid=${GRID:-$((cus * 3))}
    export REFDIR=""; [ -d "$REF" ] && REFDIR=$REF
    run_detached "$out/run.out" bash -c '
      out=$1 tune=$2 grid=$3; shift 3
      python3 "$tune/sweep.py" "$@" || exit 1
      python3 "$tune/score_plans.py" --dir "$out" --grid "$grid" ${REFDIR:+--ref "$REFDIR"} > "$out/score.txt" 2>&1
      cat "$out/score.txt"' sweep "$out" "$TUNE" "$grid" \
      --exe "$EX" --out "$out" --gpu "$gpu" --header "commit $built" "$@"
    ;;
  check)
    [ -x "$TEST" ] || { echo "$TEST missing (build without --no-build)"; exit 1; }
    run_detached "$out/check.log" bash -c '
      set -u; EX=$1; TEST=$2; G=$3; TUNE=$4
      if [ "$G" = auto ]; then G=$(python3 "$TUNE/gpu_pick.py") || { echo "no free GPU pair"; exit 1; }; fi
      export HIP_VISIBLE_DEVICES=$G; echo "== HIP $G"
      echo "== gtest"; "$TEST" 2>&1 | tail -n 3
      echo "== persistent layer, 6 shapes x 5 token counts x 2 combines"; ok=0; bad=0
      for sh in "128 8 2048 768" "8 2 4096 7168" "16 4 2048 1024" "64 6 2048 1280" "32 4 4096 1536" "256 8 7168 2048"; do
        set -- $sh
        for t in 1 8 64 256 1024; do for c in atomic per_slot; do
          r=$(timeout 300 "$EX" -gemm_kind=layer -validate=1 -warmup=3 -repeat=5 -persistent=1 -combine=$c \
                -experts=$1 -TopK=$2 -hidden=$3 -inter=$4 -NumTokens=$t 2>&1 \
              | grep -oE "differing from the CPU quantization: [0-9.]+%; output [a-z]+")
          if [[ "$r" == *": 0%; output correct" ]]; then ok=$((ok+1)); else bad=$((bad+1)); echo "FAIL E$1 k$2 H$3 I$4 T$t $c: $r"; fi
        done; done
      done
      echo "persistent layer: ok $ok, bad $bad (expect 60 / 0)"
      echo "== plan helper (-combine=auto)"
      for pt in "8 2 4096 7168 1" "8 2 4096 7168 1024" "128 8 2048 768 1" "128 8 2048 768 64" "16 4 2048 1024 1"; do
        set -- $pt
        echo "E$1 k$2 H$3 I$4 T$5: $(timeout 300 "$EX" -gemm_kind=layer -combine=auto -validate=1 -experts=$1 -TopK=$2 \
              -hidden=$3 -inter=$4 -NumTokens=$5 2>&1 | grep -oE "plan: [a-z -]+, [a-z ]+|output [a-z]+" | tr "\n" " ")"
      done
      echo "== check done"' check "$EX" "$TEST" "$gpu" "$TUNE"
    ;;
  *) echo "unknown job: $job"; exit 1 ;;
esac
