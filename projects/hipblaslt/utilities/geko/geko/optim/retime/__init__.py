# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Final strategy / XCC re-timing of the tuned gfx950 subtile winners.

- ``variants``: the (strategy, XCC) variants of a winner.
- ``seeds``: the shipped solutions of a plain problem's sizes, as extra candidate groups.
- ``decision``: the selection rule and the write-back of the chosen variant.
- ``build``: one library from all variants, dropping what TensileLite rejects.
- ``timing``: timing and validation of the built variants with hipblaslt-bench.
- ``report``: the report rows.
- ``driver``: ``retime_winners``, the loop over the completed logic files.
"""

from geko.optim.retime.decision import (
    RETIME_BIAS_MAX_LOSS,
    RETIME_MIN_GAIN,
    RETIME_SEED_BETA_MAX_LOSS,
)
from geko.optim.retime.driver import retime_winners
from geko.optim.retime.report import RETIME_COLUMNS
from geko.optim.retime.seeds import EPILOGUE_PROBLEM_KEYS
from geko.optim.retime.timing import RETIME_ROUNDS
from geko.optim.retime.variants import RETIME_VARIANTS

__all__ = [
    "EPILOGUE_PROBLEM_KEYS",
    "RETIME_BIAS_MAX_LOSS",
    "RETIME_COLUMNS",
    "RETIME_MIN_GAIN",
    "RETIME_ROUNDS",
    "RETIME_SEED_BETA_MAX_LOSS",
    "RETIME_VARIANTS",
    "retime_winners",
]
