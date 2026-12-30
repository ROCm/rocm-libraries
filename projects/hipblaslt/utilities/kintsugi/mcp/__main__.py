# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run the Kintsugi MCP server: ``python3 -m kintsugi.mcp [--work-dir DIR] [options]``."""

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
