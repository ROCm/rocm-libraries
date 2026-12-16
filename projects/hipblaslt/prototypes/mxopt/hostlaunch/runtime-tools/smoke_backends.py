#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
import fixture
import json
import os
from pathlib import Path
import sys
import torch
fixture.setup_environment()
original = fixture.logical_inputs
fixture.logical_inputs = lambda data, backend: original(data, 'flydsl')
checks = {}
for backend in ('hipbmm', 'flydsl'):
    calls, roles, ref, info = fixture.build(backend, 'probe', 2)
    checks[backend] = [fixture.strict_check(call(), ref) for call in calls]
    torch.cuda.synchronize()
    assert all(record['ok'] for record in checks[backend]), checks
prefix = Path(os.environ['ROCM_PATH']).resolve()
maps = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if 'libhipblaslt.so' in line or 'libamdhip64.so' in line})
assert all(Path(p).resolve().is_relative_to(prefix) for p in maps), maps
record = dict(pass_=True, physical_gpu=os.environ['ROCR_VISIBLE_DEVICES'], shape=[fixture.T, fixture.H2, fixture.H1], checks=checks, mapped_libraries=maps)
Path(sys.argv[1]).write_text(json.dumps(record, indent=2)+'\n')
print('HOST_BACKENDS_PASS', json.dumps(record), flush=True)
