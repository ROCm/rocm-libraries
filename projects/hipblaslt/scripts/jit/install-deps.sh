#!/usr/bin/env bash
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Install the host packages and Python environment the JIT build uses.
# Locally: bash projects/hipblaslt/scripts/jit/install-deps.sh
# Then activate the virtualenv at ${VENV_DIR:-$PWD/.venv}.

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    cmake ninja-build git g++ python3-dev python3-venv \
    libmsgpack-cxx-dev libomp-dev zlib1g-dev
# TensileLite's lockfile is what the hipBLASLt build imports. TheRock's
# lockfile is what fetch_artifacts.py imports. The two files pin shared
# packages on their own, so one pip transaction fails when those pins disagree.
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/python" -m pip install -r "${ROOT}/projects/hipblaslt/tensilelite/requirements.txt"
if [[ -f "${ROOT}/TheRock/requirements.txt" ]]; then
    python3 -m venv "${THERROCK_VENV_DIR}"
    "${THERROCK_VENV_DIR}/bin/python" -m pip install -r "${ROOT}/TheRock/requirements.txt"
fi
if [[ -n "${GITHUB_PATH:-}" ]]; then
    echo "${VENV_DIR}/bin" >> "${GITHUB_PATH}"
fi
echo "Python environment: ${VENV_DIR}"
