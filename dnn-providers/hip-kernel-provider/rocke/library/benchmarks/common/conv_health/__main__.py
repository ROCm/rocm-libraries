# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Entry point of ``python -m benchmarks.common.conv_health`` (see :mod:`.cli`)."""

import os

from .cli import main
from .collect import exit_on_sigterm

os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")
exit_on_sigterm()
raise SystemExit(main())
