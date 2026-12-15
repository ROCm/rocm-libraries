#!/bin/bash
set -euo pipefail
bash /workspace/patches/install_python.sh
source /workspace/patches/env.sh
python /workspace/patches/smoke_torch.py
