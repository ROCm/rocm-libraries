# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
import json,hashlib
from pathlib import Path
import lab,elfcode
from launch_bridge import elf_metadata
source=Path('/sweep/kernels/41dd7df5a7306d1f9273ba77109d6ab8fc0e57f09be6810524fd98fafdd4c44e.s')
from types import SimpleNamespace
caproot=Path('results/cap/hipbmm-2048_5120_1152')
meta=json.loads((caproot/'caps/64/meta.json').read_text())
cap=SimpleNamespace(elf=lab.unbundle(caproot/'co'/Path(meta['code_object']).name),meta=meta)
original=elfcode.symbols(cap.elf);generated=elfcode.symbols(lab.assemble(source,lab.code_object_version(cap.elf)));name=cap.meta['name'];x=generated[name];y=original[name];kd=name+'.kd';a=generated[kd];b=original[kd]
record=dict(kernel=name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),generated_code_bytes=len(x),shipped_code_bytes=len(y),code_prefix_equal=y[:len(x)]==x,generated_code_sha256=hashlib.sha256(x).hexdigest(),shipped_prefix_sha256=hashlib.sha256(y[:len(x)]).hexdigest(),trailing_bytes_hex=y[len(x):].hex(),descriptor_equal_ignoring_entry_offset=a[:16]+a[24:]==b[:16]+b[24:])
assert record['code_prefix_equal'] and record['descriptor_equal_ignoring_entry_offset']
Path('results/default-code-identity.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
