#!/bin/bash
# Usage: replay.sh {check,time,once} [replay.py args...]   (ASMLAB_LIB=... only matters for --real)
cd /workspace
source asmlab/scripts/env.sh
python3 asmlab/scripts/replay.py "$@" 2>&1 | grep -v -i warning
