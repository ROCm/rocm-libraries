#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
set -euo pipefail

# Runs a hipBLASLt GEMM workload under rocjitsu's race detector, emulating the
# GPU target in AMDGPU_TARGETS. The hipBLASLt artifacts for that target and the
# rocjitsu artifacts of the same build are already unpacked at ROCM_PATH. The
# workload runners live in
# projects/hipblaslt/clients/scripts/rocjitsu and write their reports, including
# summary.md for the job summary, to RACE_REPORT_DIR/<workload>.
#
# GEMM_WORKLOAD selects the workload:
#   random-gemms  RANDOM_GEMM_COUNT fixed-seed sampled GEMMs, chosen by the
#                 library's normal kernel selection.

ROCM_PATH="${ROCM_PATH:-${PWD}/build}"
AMDGPU_TARGETS="${AMDGPU_TARGETS:-}"
ROCJITSU_BIN="${ROCJITSU_BIN:-${ROCM_PATH}/bin/rocjitsu}"
RACE_REPORT_DIR="${RACE_REPORT_DIR:-${PWD}/race-reports}"
HIPBLASLT_BENCH="${HIPBLASLT_BENCH:-${ROCM_PATH}/bin/hipblaslt-bench}"
RUNNER_DIR="${RUNNER_DIR:-${PWD}/rocm-libraries/projects/hipblaslt/clients/scripts/rocjitsu}"
GEMM_WORKLOAD="${GEMM_WORKLOAD:-random-gemms}"
GEMM_WORKERS="${GEMM_WORKERS:-8}"
GEMM_TIMEOUT_SECONDS="${GEMM_TIMEOUT_SECONDS:-900}"
RANDOM_GEMM_COUNT="${RANDOM_GEMM_COUNT:-100}"
RANDOM_GEMM_SEED="${RANDOM_GEMM_SEED:-0}"
TIMING_FILE="${RACE_REPORT_DIR}/timing.tsv"

# Use the fetched runtime libraries for rocjitsu and the benchmark.
LLVM_RUNTIME_ROOT="${ROCM_PATH}/lib/llvm/lib"
export ROCM_PATH
export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/lib/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib/rocm_sysdeps/lib:"\
"${LLVM_RUNTIME_ROOT}:${LLVM_RUNTIME_ROOT}/$(uname -m)-unknown-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# rocjitsu emulates one GPU at a time, so the job runs one target and selects
# that target's emulator profile from the installed rocjitsu configs.
case "${AMDGPU_TARGETS}" in
  gfx942) default_config="gfx942_cdna3_kmd.json" ;;
  gfx950) default_config="gfx950_mi350x_kmd.json" ;;
  *)
    echo "AMDGPU_TARGETS must name one supported target (gfx942 or gfx950), not '${AMDGPU_TARGETS}'" >&2
    exit 1
    ;;
esac
ROCJITSU_CONFIG="${ROCJITSU_CONFIG:-${ROCM_PATH}/share/rocjitsu/configs/${default_config}}"

mkdir -p "${RACE_REPORT_DIR}"
: >"${TIMING_FILE}"

# Print each stage's duration and exit status at exit, and add them to the
# GitHub job summary ahead of the workload's own summary.
print_timing_summary() {
  echo ""
  echo "=== rocjitsu GEMM race check stages ==="
  printf "%-28s %10s %6s\n" "stage" "seconds" "status"
  while IFS=$'\t' read -r label seconds status; do
    printf "%-28s %10s %6s\n" "${label}" "${seconds}" "${status}"
  done <"${TIMING_FILE}"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
      echo "### rocjitsu GEMM race check stages (${GEMM_WORKLOAD}, ${AMDGPU_TARGETS})"
      echo ""
      echo "| Stage | Seconds | Exit status |"
      echo "| --- | ---: | ---: |"
      while IFS=$'\t' read -r label seconds status; do
        echo "| ${label} | ${seconds} | ${status} |"
      done <"${TIMING_FILE}"
      echo ""
    } >>"${GITHUB_STEP_SUMMARY}"
  fi
}
trap print_timing_summary EXIT

run_timed() {
  local label="$1"
  shift
  echo "::group::${label}"
  local start status
  start="$(date +%s)"
  set +e
  "$@"
  status=$?
  set -e
  echo "::endgroup::"
  printf "%s\t%s\t%s\n" "${label}" "$(($(date +%s) - start))" "${status}" \
    | tee -a "${TIMING_FILE}"
  return "${status}"
}

BENCH_DIR="$(dirname "${HIPBLASLT_BENCH}")"
for path in "${HIPBLASLT_BENCH}" "${BENCH_DIR}/hipblaslt_gentest.py" \
  "${BENCH_DIR}/hipblaslt_template.yaml" "${BENCH_DIR}/hipblaslt_common.yaml" \
  "${ROCJITSU_BIN}" "${ROCJITSU_CONFIG}" "${RUNNER_DIR}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Required input not found: ${path}" >&2
    exit 1
  fi
done

# The packaged launcher reports the rocm-systems revision it was built from.
ROCJITSU_VERSION="$("${ROCJITSU_BIN}" --version)"
echo "${ROCJITSU_VERSION}"
ROCJITSU_REVISION="$(sed -n 's/^git revision: //p' <<<"${ROCJITSU_VERSION}")"
ROCJITSU_REVISION="${ROCJITSU_REVISION:-unknown}"

case "${GEMM_WORKLOAD}" in
  random-gemms)
    run_timed "random GEMMs" python3 "${RUNNER_DIR}/rocjitsu_random_gemms.py" \
      --rocjitsu "${ROCJITSU_BIN}" \
      --client "${HIPBLASLT_BENCH}" \
      --config "${ROCJITSU_CONFIG}" \
      --reports "${RACE_REPORT_DIR}/${GEMM_WORKLOAD}" \
      --target "${AMDGPU_TARGETS}" \
      --workers "${GEMM_WORKERS}" \
      --timeout "${GEMM_TIMEOUT_SECONDS}" \
      --rocjitsu-revision "${ROCJITSU_REVISION}" \
      --continue-on-failure \
      --count "${RANDOM_GEMM_COUNT}" \
      --seed "${RANDOM_GEMM_SEED}"
    ;;
  *)
    echo "Unsupported GEMM_WORKLOAD: ${GEMM_WORKLOAD}" >&2
    exit 1
    ;;
esac
