# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run hipblaslt-kintsugi from the hipBLASLt utilities directory."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
