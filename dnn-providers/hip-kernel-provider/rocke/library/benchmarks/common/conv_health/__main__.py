# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Entry point of ``python -m benchmarks.common.conv_health`` (see :mod:`.cli`)."""

import os

from .cli import main

os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")
raise SystemExit(main())
