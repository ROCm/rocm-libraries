# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Serve Kintsugi to an agent over the Model Context Protocol, on stdin and stdout.

The server needs only the standard library to speak the protocol. Its tools call the advisor
(``kintsugi.advisor``), which uses the logic tree, TensileLite's loader and, when asked, Origami
or a GPU.
"""
