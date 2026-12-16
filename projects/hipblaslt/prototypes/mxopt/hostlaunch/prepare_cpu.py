#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build case-specific normal library logic from the accepted v23 configs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--checkout', type=Path, required=True)
parser.add_argument('--records', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--case')
parser.add_argument('--hashes', type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.checkout / 'projects/hipblaslt/tensilelite'))
from tensilelite import LibraryIO
from tensilelite.Common.Capabilities import makeIsaInfoMap
from tensilelite.Common.Types import DebugConfig, IsaVersion
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.SolutionStructs import ProblemType, Solution
from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
from tensilelite.Toolchain.Component import Assembler

isa = IsaVersion(9, 5, 0)
prefix = Path(os.environ['ROCM_PATH'])
assembler = Assembler(prefix / 'llvm/bin/clang', '4')
caps = makeIsaInfoMap([isa], str(prefix / 'llvm/bin/clang++'))
root = args.checkout / 'projects/hipblaslt/prototypes/mxopt'
all_checks = []
accepted_hashes = json.loads(args.hashes.read_text()) if args.hashes else {}
for result in sorted(root.glob('*/results.json')):
    case = result.parent.name
    if args.case and args.case != case:
        continue
    data = json.loads(result.read_text())
    shape = data['shapes'][0]
    out = args.out / case
    (out / 'logic').mkdir(parents=True, exist_ok=True)
    (out / 'generated').mkdir(exist_ok=True)
    fallback = args.records / case / 'drivers/specs/config.json'
    base = json.loads(fallback.read_text()) if fallback.exists() else None
    spec_rows_path = args.records / case / 'drivers/specs/rows.json'
    spec_rows = {r['label']: r for r in json.loads(spec_rows_path.read_text())} if spec_rows_path.exists() else {}
    groups = {}
    checks = []
    for row_number, row in enumerate(shape['rows']):
        for mode in (1, 0):
            config = copy.deepcopy(row.get('config'))
            if config is None:
                if base is None:
                    raise ValueError(f'{case}/{row_number}: missing exact config')
                config = copy.deepcopy(base)
                if case == 'm1152-n128-k5120' and row_number > 0:
                    config.update(spec_rows[row['label']]['params'])
                else:
                    config.update(row.get('params') or {})
                config.update(MxOpts=row.get('mxopts') or [], MxDescriptorM=shape['M'], MxDescriptorN=shape['N'])
            if mode == 0 and row.get('config_plsin0'):
                config = copy.deepcopy(row['config_plsin0'])
            if case == 'm1152-n2048-k5120' and any(x.startswith('AIHPBLAS-5999-compact-scales') for x in config.get('MxOpts', [])):
                config['ProblemType']['MXBlockFreeA'] = 32
            if case == 'm1152-n2048-k5120' and row_number >= 18:
                config['NonTemporalD'] = 4
            config['PostLoopStoreInNll'] = mode
            if len(config['MatrixInstruction']) == 9:
                config.update(matrixInstructionToMIParameters(config['MatrixInstruction'], isa, 64,
                    ProblemType(config['ProblemType'], False), [16, 16, config.get('LocalSplitU', 1)], caps))
            sol = Solution(config, False, True, False, assembler, caps, srcName='hostlaunch')
            if not sol.get('Valid'):
                raise ValueError(f'{case}/{row_number}/{mode}: {sol.get("RejectReason")}')
            error, source = KernelWriterAssembly(assembler, DebugConfig(printSolutionRejectionReason=True)).getSourceFileString(sol.getKernels()[0])
            if error:
                raise ValueError(f'{case}/{row_number}/{mode}: writer error {error}')
            digest = hashlib.sha256(source.encode()).hexdigest()
            if mode:
                url = row['kernel']
            else:
                url = row.get('kernel_plsin0') or row.get('plsin0_kernel') or row['kernel'].replace('plsin1', 'plsin0')
            relative = url.split('/projects/hipblaslt/', 1)[1]
            accepted = args.checkout / 'projects/hipblaslt' / relative
            expected = hashlib.sha256(accepted.read_bytes()).hexdigest() if accepted.exists() else accepted_hashes.get(str(accepted.relative_to(root)))
            record = dict(case=case, row=row_number, label=row.get('label'), mode=mode,
                          sha256=digest, accepted_sha256=expected, identical=digest == expected,
                          config=config, mxopts=row.get('mxopts') or [], launch_spec=row.get('launch_spec'),
                          previous_us=row.get('median_us') if mode else row.get('plsin0_us'))
            (out / 'generated' / f'row{row_number:02d}-plsin{mode}.s').write_text(source)
            checks.append(record)
            if not record['identical']:
                print('BYTE_MISMATCH', case, row_number, mode, digest, expected, flush=True)
            # The normal serializer retains each solution's derived fields.
            sol['PostLoopStoreInNll'] = bool(sol['PostLoopStoreInNll'])
            sol['SolutionIndex'] = len(checks) - 1
            key = json.dumps(config['ProblemType'], sort_keys=True)
            groups.setdefault(key, []).append(sol)
            print('GENERATED', case, row_number, mode, digest, record['identical'], flush=True)
    for group_number, solutions in enumerate(groups.values()):
        logic = LibraryIO.createLibraryLogic('hostlaunch', 'gfx950', [], 'FreeSize',
            (solutions[0]['ProblemType'], solutions, [2, 0, 1, 3], None, None, None, None, 'DeviceEfficiency'))
        LibraryIO.writeYAML(str(out / 'logic' / f'gfx950-group{group_number:02d}.yaml'), logic)
    (out / 'generation.json').write_text(json.dumps(checks, indent=2, default=str) + '\n')
    all_checks.extend(checks)
(args.out / (args.case + '-generation-summary.json' if args.case else 'generation-summary.json')).write_text(json.dumps(dict(rows=len(all_checks), identical=sum(r['identical'] for r in all_checks), pass_=all(r['identical'] for r in all_checks)), indent=2) + '\n')
if not all(r['identical'] for r in all_checks):
    sys.exit(1)
