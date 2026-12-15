# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Generate N32 split-K rows in both PLSIN modes with source/assembly hashes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

W = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[6])
p.add_argument('--output', type=Path, default=W/'generated')
p.add_argument('--descriptors', type=int, nargs='+', default=[1152])
p.add_argument('--all-off', action='store_true')
p.add_argument('--descriptor-n', type=int, default=32)
p.add_argument('--config', type=Path, default=W/'specs/config.json')
p.add_argument('--no-assemble', action='store_true')
p.add_argument('--rows', type=Path, default=W/'specs/rows.json')
a = p.parse_args()
sys.path.insert(0, str(a.source/'projects/hipblaslt/tensilelite'))
from tensilelite.SolutionStructs import Solution, ProblemType
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Common.Types import DebugConfig, IsaVersion
from tensilelite.Common.Capabilities import makeIsaInfoMap

isa = IsaVersion(9, 5, 0)
assembler = Assembler(Path('/opt/rocm/llvm/bin/clang'), '4')
caps = makeIsaInfoMap([isa], '/opt/rocm/llvm/bin/clang++')
config = json.loads(a.config.read_text())
rows = json.loads(a.rows.read_text())
a.output.mkdir(parents=True, exist_ok=True)
records = []
for m in a.descriptors:
    target = a.output/f'm{m}'
    target.mkdir(exist_ok=True)
    for row in rows:
        if row.get("descriptors") and m not in row["descriptors"]:
            continue
        for mode in [1, 0]:
            c = copy.deepcopy(config)
            c.update(row['params'])
            c.update(row.get('params_by_m', {}).get(str(m), {}))
            c.update(PostLoopStoreInNll=mode, MxOpts=[] if a.all_off else row.get('mxopts_by_m', {}).get(str(m), row['mxopts']), MxDescriptorM=m, MxDescriptorN=a.descriptor_n)
            c.update(matrixInstructionToMIParameters(c['MatrixInstruction'], isa, 64, ProblemType(c['ProblemType'], False), [16, 16, 1], caps))
            sol = Solution(c, False, True, False, assembler, caps, srcName='convsk32')
            if not sol.get('Valid'):
                raise RuntimeError(sol.get('RejectReason'))
            k = sol.getKernels()[0]
            err, assembly = KernelWriterAssembly(assembler, DebugConfig(printSolutionRejectionReason=True)).getSourceFileString(k)
            if err:
                raise RuntimeError(err)
            f = target/f"{row['label']}-plsin{mode}.s"
            f.write_text(assembly)
            if not a.no_assemble:
                obj, co = f.with_suffix('.o'), f.with_suffix('.hsaco')
                subprocess.run(['/opt/rocm/llvm/bin/clang', '-x', 'assembler', '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx950', '-c', str(f), '-o', str(obj)], check=True)
                subprocess.run(['/opt/rocm/llvm/bin/ld.lld', '-shared', str(obj), '-o', str(co)], check=True)
            records.append(dict(M=m, N=a.descriptor_n, K=5120, label=row['label'], mode=mode, sha256=hashlib.sha256(f.read_bytes()).hexdigest(), params=c, macro_tile=[k['MacroTile0'], k['MacroTile1']], threads=k['NumThreads']))
            print(m, row['label'], mode, records[-1]['sha256'], flush=True)
(a.output/'records.json').write_text(json.dumps(records, indent=2, default=str)+'\n')
