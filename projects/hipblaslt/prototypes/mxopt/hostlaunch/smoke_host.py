#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check one assigned GPU and reject ROCm native mappings outside the private prefix."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import sys

root = Path(sys.argv[1]).resolve()
prefix = Path(os.environ['ROCM_PATH']).resolve()
if os.environ.get("MXOPT_HOST_OVERLAY"):
    import overlay_sdk
import torch
assert torch.__version__ == '2.16.0a0+rocm10.3.0a20261127', torch.__version__
assert importlib.metadata.version('flydsl') == '0.4.0'
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
x = torch.ones(8, device='cuda')
assert x.sum().item() == 8
native = []
for line in Path('/proc/self/maps').read_text().splitlines():
    path = line.split()[-1]
    if not path.startswith('/'):
        continue
    if any(name in Path(path).name for name in ('libamdhip', 'libhsa-runtime', 'libamd_comgr', 'libhipblas', 'librocblas', 'libMIOpen', 'librocfft', 'libhiprtc')):
        resolved = Path(path).resolve()
        assert resolved.is_relative_to(prefix) or (os.environ.get('MXOPT_HOST_OVERLAY') and resolved.is_relative_to(Path(os.environ['MXOPT_HOST_OVERLAY']))), resolved
        native.append(str(resolved))
assert any('libamdhip64' in path for path in native), native
record = dict(pass_=True, torch=torch.__version__, flydsl=importlib.metadata.version('flydsl'), prefix=str(prefix), mappings=sorted(set(native)))
for name in ('libamdhip64.so', 'libhipblaslt.so'):
    selected = Path(os.environ['MXOPT_HOST_OVERLAY']) if name == 'libhipblaslt.so' and os.environ.get('MXOPT_HOST_OVERLAY') else prefix
    with (selected/'lib'/name).open('rb') as stream:
        record[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
(root/'host-smoke.json').write_text(json.dumps(record, indent=2)+'\n')
print('HOST_SMOKE_PASS', json.dumps(record), flush=True)
