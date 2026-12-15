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
# run_exp.sh options go before JOB; whatever follows JOB goes to the job.
#
# check and sweep run detached (setsid; an ssh drop does not stop them); the script prints how to
# follow them.
#
# Paths, all under /home/jefyang/moe_tmp/exp (environment overrides):
#   SRC=.../exp/src       a checkout of rocm-libraries used only for this; it is moved to each pulled
#                         commit. E.g. a worktree of an existing sparse clone:
#                           git -C <clone> fetch origin users/jefyang/ck/moe_mxfp4_exp
#                           git -C <clone> worktree add --no-checkout .../exp/src FETCH_HEAD
#                           git -C .../exp/src sparse-checkout set --cone projects/composablekernel
#                           git -C .../exp/src checkout --detach FETCH_HEAD
#   BUILD=.../exp/build   its build (.../exp/build_<defs> with CXX_DEFS)
#   CXX_DEFS="-D..."      compile definitions of a tile variant (see MXMoeFlatmmConfig), e.g.
#                         CXX_DEFS="-DMX_MOE_GU_N_TILE=128"; built in its own BUILD directory
#   OUT_BASE=.../exp/runs results: <date>_<commit>_<job>[_<tag>]/ with meta.txt
# Also BRANCH, ARCH, JOBS, GRID, and REF (reference sweep for score_plans.py --ref; default
# /home/jefyang/moe_tmp/packet_f19-17/reference_256cu, used if it exists).
set -euo pipefail
EXP=/home/jefyang/moe_tmp/exp
SRC=${SRC:-$EXP/src}
CXX_DEFS=${CXX_DEFS:-}
defs_name=$(sed 's/-D//g; s/MX_MOE_//g; s/[^A-Za-z0-9=]\+/_/g; s/^_//; s/_$//' <<<"$CXX_DEFS" | tr 'A-Z' 'a-z')
BUILD=${BUILD:-$EXP/build${defs_name:+_$defs_name}}
OUT_BASE=${OUT_BASE:-$EXP/runs}
BRANCH=${BRANCH:-users/jefyang/ck/moe_mxfp4_exp}
ARCH=${ARCH:-gfx1250}
JOBS=${JOBS:-32}
REF=${REF:-/home/jefyang/moe_tmp/packet_f19-17/reference_256cu}
REL=projects/composablekernel/example/ck_tile/18_flatmm/mxgemm/tune
usage() { sed -n '2,/^set -euo/p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'; }
[ -e "$SRC/.git" ] || { echo "$SRC is not a git checkout; see run_exp.sh --help (SRC)"; usage; exit 1; }
pull=1 build=1 rebuild=0 gpu=auto tag="" fg=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-pull) pull=0 ;; --no-build) build=0 ;; --rebuild) rebuild=1 ;; --fg) fg=1 ;;
    --gpu) gpu=$2; shift ;; --tag) tag=$2; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac; shift
done
job=${1:-}; [ -n "$job" ] && shift || { usage; exit 1; }
for a in "$@"; do
  case "$a" in --no-pull|--no-build|--rebuild|--fg|--tag)
    echo "$a after the job: run_exp.sh options go before the job name ($job)"; exit 1 ;; esac
done

# 1. Pull, then run the pulled copy of this script (it may have changed).
if [ $pull = 1 ] && [ -z "${RUN_EXP_PULLED:-}" ]; then
  if ! git -C "$SRC" diff --quiet HEAD -- projects/composablekernel; then
    echo "local changes in $SRC/projects/composablekernel: commit or drop them, or use --no-pull"; exit 1
  fi
  git -C "$SRC" fetch -q origin "$BRANCH"
  git -C "$SRC" checkout -q --detach FETCH_HEAD
  args=(); [ $build = 0 ] && args+=(--no-build); [ $rebuild = 1 ] && args+=(--rebuild)
  [ $fg = 1 ] && args+=(--fg); [ "$gpu" != auto ] && args+=(--gpu "$gpu"); [ -n "$tag" ] && args+=(--tag "$tag")
  RUN_EXP_PULLED=1 SRC=$SRC BUILD=$BUILD exec bash "$SRC/$REL/run_exp.sh" --no-pull "${args[@]}" "$job" "$@"
fi
commit=$(git -C "$SRC" rev-parse --short=11 HEAD)
echo "== $SRC at $commit: $(git -C "$SRC" log -1 --format=%s)"
[ -n "$CXX_DEFS" ] && echo "== variant $CXX_DEFS, build $BUILD"

# 2. Build when the commit changed (or --rebuild).
EX=$BUILD/bin/tile_example_mx_moe_flatmm; TEST=$BUILD/bin/test_tile_mx_moe_flatmm
targets="tile_example_mx_moe_flatmm"; [ "$job" = check ] && targets="$targets test_tile_mx_moe_flatmm"
if [ $build = 1 ]; then
  stamp=$BUILD/.built_commit
  need=$rebuild
  for t in $targets; do [ -x "$BUILD/bin/$t" ] || need=1; done
  [ "$(cat "$stamp" 2>/dev/null)" = "$commit${CXX_DEFS:+ $CXX_DEFS}" ] || need=1
  if [ $need = 1 ]; then
    [ -f "$BUILD/CMakeCache.txt" ] || echo "== configuring $BUILD (log: $BUILD.cmake.log, a minute or two)"
    [ -f "$BUILD/CMakeCache.txt" ] || cmake -S "$SRC/projects/composablekernel" -B "$BUILD" \
        -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
        -DGPU_TARGETS="$ARCH" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS=$CXX_DEFS" \
        > "$BUILD.cmake.log" 2>&1 \
      || { echo "cmake failed: $BUILD.cmake.log"; exit 1; }
    echo "== building $targets (log: $BUILD.make.log; about 10 min from scratch)"
    make -C "$BUILD" -j"$JOBS" $targets > "$BUILD.make.log" 2>&1 \
      || { grep -m5 -E 'error' "$BUILD.make.log"; echo "build failed: $BUILD.make.log"; exit 1; }
    echo "$commit${CXX_DEFS:+ $CXX_DEFS}" > "$stamp"
  else
    echo "== build is at $commit already"
  fi
fi
[ "$job" = build ] && exit 0
[ -x "$EX" ] || { echo "$EX missing: build first"; exit 1; }
built_as=$(cat "$BUILD/.built_commit" 2>/dev/null || echo unknown)
built=${built_as%% *}
[ "$built" = "$commit" ] || echo "warning: the build is at $built, the checkout at $commit"
[ "$built_as" = "$built${CXX_DEFS:+ $CXX_DEFS}" ] || echo "warning: $BUILD was built as '$built_as'"

# 3. Result directory and metadata.
out=$OUT_BASE/$(date +%Y%m%d_%H%M%S)_${built}_$job${defs_name:+_$defs_name}${tag:+_$tag}
mkdir -p "$out"
# CUs and the persistent kernel's resident grid, from the binary (an occupancy query, no launch;
# rocminfo is not reliable on every host).
info=$( ( [ "$gpu" != auto ] && export HIP_VISIBLE_DEVICES=$gpu; timeout 60 "$EX" -gemm_kind=info ) 2>/dev/null || true)
cus=$(awk '$1 == "cus" {print $2}' <<<"$info"); cus=${cus:-0}
rgrid=$(awk '$1 == "resident_grid" {print $2}' <<<"$info"); rgrid=${rgrid:-0}
{ echo "commit $built"; echo "branch $BRANCH"; echo "date $(date -Is)"; echo "job $job $*"
  echo "hip $(/opt/rocm/bin/hipconfig --version 2>/dev/null)"; echo "cus $cus"; echo "resident_grid $rgrid"
  echo "defs ${CXX_DEFS:-none}"
  env | grep '^MOE_' | sed 's/^/env /' || true; } > "$out/meta.txt"   # experimental knobs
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
  echo "   stop:   kill -- -$(cat "$out/pid")   (the whole process group)"
}

case "$job" in
  layer)
    g=$(pick_gpu --samples 2 --interval 3) || { echo "no free GPU pair (use --gpu N)"; exit 1; }
    echo "== HIP $g: $EX -gemm_kind=layer $*"
    HIP_VISIBLE_DEVICES=$g "$EX" -gemm_kind=layer "$@" 2>&1 | tee "$out/layer.log"
    ;;
  sweep)
    grid=${GRID:-$rgrid}
    [ "$grid" -gt 0 ] || { echo "could not read the resident grid ($EX -gemm_kind=info); set GRID"; exit 1; }
    export REFDIR=""; [ -d "$REF" ] && REFDIR=$REF
    run_detached "$out/run.out" bash -c '
      out=$1 tune=$2 grid=$3; shift 3
      python3 "$tune/sweep.py" "$@" || exit 1
      python3 "$tune/score_plans.py" --dir "$out" --grid "$grid" ${REFDIR:+--ref "$REFDIR"} > "$out/score.txt" 2>&1
      cat "$out/score.txt"' sweep "$out" "$TUNE" "$grid" \
      --exe "$EX" --out "$out" --gpu "$gpu" --header "commit $built${CXX_DEFS:+ $CXX_DEFS}" "$@"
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
