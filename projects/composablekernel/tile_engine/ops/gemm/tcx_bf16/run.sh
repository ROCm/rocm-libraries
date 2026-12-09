#!/bin/bash
# All 157 TCX GEMM shapes, timed as plain BF16 GEMMs with CK Tile on gfx1250 (shapes.csv has the
# per-shape proxy notes: bias not timed, M split into chunks, shared batch operand, lead dim).
#   unbatched rcr (94), rrr (34), crr (1): adaptive search over the TDM/async + comp_tdm_v3
#     pipelines, then the winners re-timed with --verify (5 launches each).
#   batched rrr (20), crr (4), rcr (4): every kernel of the batched TDM config, with --verify.
# usage: run.sh OUT_DIR [GPU|auto]      (auto: first idle partition pair, its first partition)
#   env: WORKERS (default 16), STAGES (default: all of "rcr rrr crr rrr_batched crr_batched
#        rcr_batched")
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?usage: run.sh OUT_DIR [GPU|auto]}; G=${2:-auto}
WORKERS=${WORKERS:-16}; STAGES=${STAGES:-"rcr rrr crr rrr_batched crr_batched rcr_batched"}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
exec > >(tee -a "$OUT/run.log") 2>&1
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
cd "$HERE/.."   # tile_engine/ops/gemm
DISP=$(cd ../../../dispatcher && pwd)
has() { case " $STAGES " in *" $1 "*) return 0 ;; esac; return 1; }

echo "== $(date -u '+%F %T') UTC on $(hostname -s), commit $(git log -1 --format='%h %cd' --date=short)"
echo "== stages: $STAGES"

# Every kernel build links the dispatcher's static library: build it once if missing.
if [ ! -f "$DISP/build/libck_tile_dispatcher.a" ]; then
  echo "== $(date -u +%T) building $DISP/build/libck_tile_dispatcher.a"
  mkdir -p "$DISP/build" && (cd "$DISP/build" && cmake .. -DCMAKE_PREFIX_PATH=/opt/rocm \
      -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1250 \
      > "$OUT/dispatcher_build.log" 2>&1 && make -j32 ck_tile_dispatcher >> "$OUT/dispatcher_build.log" 2>&1) \
    || { echo "dispatcher build failed: see $OUT/dispatcher_build.log"; exit 1; }
fi

if [ "$G" = auto ]; then G=$(python3 "$HERE/pick_gpu.py") || { echo "no free GPU pair"; exit 1; }; fi
echo "== GPU (HIP index) $G"
rocminfo 2>/dev/null | awk '/Name: *gfx/ {g = 1} g && /Max Clock Freq/ {sub(/^ */, ""); print "== gfx " $0; exit}'

CFG="gemm_universal/configs/default_config_gfx1250.json gemm_universal/configs/gfx1250_bf16_comp_tdm_v3.json"
PIPE=comp_async,comp_tdm,comp_tdm_v2,comp_tdm_pc,comp_tdm_v3
for L in rcr rrr crr; do
  has "$L" || continue
  RUN="$CFG --pipelines $PIPE --variant gemm_universal --arch gfx1250 --dtype bf16 --layout $L \
       --problems $HERE/problems_$L.json"
  echo "== $(date -u +%T) search $L"
  python3 gemm_full_benchmark.py $RUN --devices "$G," --workers "$WORKERS" \
      --search-config "$HERE/search_$L.json" --search-output-dir "$OUT/search_$L"
  echo "== $(date -u +%T) search $L rc=$?"
  if [ -s "$OUT/search_$L/winners.json" ]; then
    echo "== $(date -u +%T) recheck $L"
    python3 gemm_full_benchmark.py $RUN --devices "$G," --workers "$WORKERS" \
        --pairs "$OUT/search_$L/winners.json" --verify --repeat-top 1 --repeat-count 5 \
        --csv "$OUT/recheck_$L.csv" --failures-csv "$OUT/failures_$L.csv"
    echo "== $(date -u +%T) recheck $L rc=$?"
  else
    echo "== no winners.json for $L: see $OUT/search_$L/summary.json"
  fi
  python3 "$HERE/collect.py" "$OUT"
done

for L in rrr crr rcr; do
  has "${L}_batched" || continue
  echo "== $(date -u +%T) batched $L"
  python3 batched_gemm_full_benchmark.py batched_gemm/configs/tdm_config_gfx1250.json \
      --arch gfx1250 --dtype bf16 --layout "$L" --problems "$HERE/problems_${L}_batched.json" \
      --devices "$G," --workers "$WORKERS" --verify --csv "$OUT/batched_$L.csv"
  echo "== $(date -u +%T) batched $L rc=$?"
  python3 "$HERE/collect.py" "$OUT"
done

echo "== $(date -u '+%F %T') UTC done"
