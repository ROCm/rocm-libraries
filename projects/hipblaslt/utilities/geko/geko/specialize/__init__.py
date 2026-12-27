# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""geko --specialize: one bespoke kernel per traced call identity.

- ``calls``: mask-128 trace ingestion into call identities with summed counts.
- ``recipe``: the stock solution each traced call ran, from the baseline's MatchTable.
- ``facts``: what a call's record proves, and the narrowing it allows.
- ``writer``: the driver, the bespoke logic and the output files.
"""
