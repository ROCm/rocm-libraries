#!/bin/bash
# TCX bias shapes (86), timed as plain BF16 GEMMs (no bias) with CK Tile on gfx1250.
#   rcr (71) and rrr (7): adaptive search over the TDM/async + comp_tdm_v3 pipelines, then the
#   winners re-timed with --verify (5 launches each). rrr batched (8): every kernel of the
#   batched TDM config, with --verify.
# usage: run.sh OUT_DIR [GPU|auto]      (auto: first idle partition pair, its first partition)
#   env: WORKERS (default 16), STAGES (default "rcr rrr batched")
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?usage: run.sh OUT_DIR [GPU|auto]}; G=${2:-auto}
WORKERS=${WORKERS:-16}; STAGES=${STAGES:-"rcr rrr batched"}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
exec > >(tee -a "$OUT/run.log") 2>&1
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
cd "$HERE/.."   # tile_engine/ops/gemm

echo "== $(date -u '+%F %T') UTC on $(hostname -s), commit $(git log -1 --format='%h %cd' --date=short)"
if [ "$G" = auto ]; then G=$(python3 "$HERE/pick_gpu.py") || { echo "no free GPU pair"; exit 1; }; fi
echo "== GPU (HIP index) $G"
rocminfo 2>/dev/null | grep -m1 -E 'Max Clock Freq' | sed 's/^ */== /'

CFG="gemm_universal/configs/default_config_gfx1250.json gemm_universal/configs/gfx1250_bf16_comp_tdm_v3.json"
PIPE=comp_async,comp_tdm,comp_tdm_v2,comp_tdm_pc,comp_tdm_v3
for L in rcr rrr; do
  case " $STAGES " in *" $L "*) ;; *) continue ;; esac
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
done

case " $STAGES " in *" batched "*)
  echo "== $(date -u +%T) batched rrr"
  python3 batched_gemm_full_benchmark.py batched_gemm/configs/tdm_config_gfx1250.json \
      --arch gfx1250 --dtype bf16 --layout rrr --problems "$HERE/problems_rrr_batched.json" \
      --devices "$G," --workers "$WORKERS" --verify --csv "$OUT/batched_rrr.csv"
  echo "== $(date -u +%T) batched rrr rc=$?" ;;
esac

python3 "$HERE/collect.py" "$OUT"
echo "== $(date -u '+%F %T') UTC done"
