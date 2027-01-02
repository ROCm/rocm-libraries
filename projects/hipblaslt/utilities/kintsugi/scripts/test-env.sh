# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Usage: source projects/hipblaslt/utilities/kintsugi/scripts/test-env.sh   (from bash)
#
# CPU-only environment for both Kintsugi suites. It puts this checkout's utilities and
# TensileLite on PYTHONPATH and tells the GPU runtimes to show no device. Do not source it
# in a shell that runs GPU work.
#
#   KINTSUGI_ROCISA    directory that holds a built rocisa package, when rocisa is not
#                      installed. Without rocisa the generator tests of both suites skip.
#   KINTSUGI_SCORER    the origami-score executable. The scorer tests skip without it.
#   KINTSUGI_CHROMIUM  a Chromium executable, or 1 for Playwright's. The browser tests skip
#                      without it.
#
# The tests of the automatic split use the origami Python package (rocm-origami) of the
# interpreter that runs them. They skip without it, and without its simds_per_cu bindings,
# which are a separate Origami change that Kintsugi depends on.

_kintsugi_scripts=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd) || return 2 2>/dev/null || exit 2
kintsugi_hipblaslt=$(cd "$_kintsugi_scripts/../../.." && pwd)
unset _kintsugi_scripts

# The suites run from other directories, so relative paths are resolved here.
if [ -n "${KINTSUGI_ROCISA:-}" ]; then
    KINTSUGI_ROCISA=$(cd "$KINTSUGI_ROCISA" && pwd) || return 2 2>/dev/null || exit 2
fi
case "${KINTSUGI_SCORER:-}" in
    */*) export KINTSUGI_SCORER="$(cd "$(dirname "$KINTSUGI_SCORER")" && pwd)/$(basename "$KINTSUGI_SCORER")" ;;
esac

export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$kintsugi_hipblaslt/utilities:$kintsugi_hipblaslt/tensilelite${KINTSUGI_ROCISA:+:$KINTSUGI_ROCISA}${PYTHONPATH:+:$PYTHONPATH}"
