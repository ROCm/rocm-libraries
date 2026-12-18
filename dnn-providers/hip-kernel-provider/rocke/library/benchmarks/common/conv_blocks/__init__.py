# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Block microbenchmarks of the convolution kernels.

A block kernel does one thing a conv kernel does (load a tile, hand it over
through LDS, run the MFMA loop, store the epilogue) with the shared helper
calls the production builders make, and is timed against a ceiling kernel
that does the same amount of that one thing in the cheapest form. A change to
a shared helper is then measured once, in isolation, as "this block moved
against its ceiling". The ``ab`` command confirms on one whole catalog
instance, base against head in one process.

``README.md`` in this package has the selection of blocks, the reasoning for
every ceiling and the commands; ``python -m benchmarks.common.conv_blocks``
is the entry point. Importing the package imports nothing else.
"""
