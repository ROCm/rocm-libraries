#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Runs the hipTensor benchmarks and the GEMM baseline of their contractions.

  hiptensor_bench.py run  [--bench-dir DIR] --output-dir OUT [options]
      Runs the benchmark entries of the installed bench CTestTestfile.cmake
      (<prefix>/bin/hiptensor/bench), with this script's timing, flushing and clock options
      instead of the entries' own run counts. Writes one CSV per entry and manifest.json
      (GPU, options, environment) to OUT.

  hiptensor_bench.py gemm --output-dir OUT [options]
      Times, for every contraction in OUT's CSVs, a GEMM of the same M, N and K (the free
      extents of A, of B, and the contracted extents) and the same data types, with
      hipblaslt-bench, rocblas-bench or hipblas-bench, and the timing, flushing and clock
      options the contraction ran with (manifest.json; the command line's for results
      without them). Writes OUT/gemm_baseline.csv, replacing it only when a GEMM ran.
      This GEMM, which does the same arithmetic, is the reference a contraction is compared
      with (as in TCCG).

Plot the results with hiptensor_plot.py. See README.md.
"""

import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_model  # noqa: E402

MANIFEST = 'manifest.json'
GEMM_BASELINE = 'gemm_baseline.csv'

# Options of the bench entries that this script sets itself
RUN_COUNT_OPTIONS = ('--hot_runs', '--cold_runs', '--min_bench_ms', '-v', '-o',
                     '--flush_batch_count', '--flush_memory_size', '--plan_cache_file')
PLAN_CACHE = 'plan_cache.bin'


# ------------------------------------------------------------------------------------------
# Benchmark entries


def parse_ctest_file(path):
    """
    The add_test entries of a CTestTestfile.cmake, as (name, executable, arguments, skip),
    with the executable and -y paths made absolute (they are relative to the file's
    directory) and skip the SKIP_REGULAR_EXPRESSION patterns of the entry: output that
    matches one of them marks the run as skipped (an unsupported GPU), not failed.
    """
    base = Path(path).resolve().parent
    entries = []
    skips = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith('set_tests_properties('):
            words = shlex.split(line[len('set_tests_properties('):].rstrip(')'))
            if 'SKIP_REGULAR_EXPRESSION' in words:
                value = words[words.index('SKIP_REGULAR_EXPRESSION') + 1]
                skips[words[0]] = [pattern for pattern in value.split(';') if pattern]
            continue
        if not line.startswith('add_test('):
            continue
        words = shlex.split(line[len('add_test('):].rstrip(')'))
        if len(words) < 2:
            continue
        name, executable, arguments = words[0], words[1], words[2:]
        executable = str((base / executable).resolve())
        resolved = []
        for i, argument in enumerate(arguments):
            if i > 0 and arguments[i - 1] == '-y':
                argument = str((base / argument).resolve())
            resolved.append(argument)
        entries.append([name, executable, resolved, []])
    for entry in entries:
        entry[3] = skips.get(entry[0], [])
    return [tuple(entry) for entry in entries]


def ctest_labels(path):
    """{entry name: [labels]} of the set_tests_properties LABELS of a CTestTestfile.cmake."""
    labels = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line.startswith('set_tests_properties('):
            continue
        words = shlex.split(line[len('set_tests_properties('):].rstrip(')'))
        if 'LABELS' in words:
            value = words[words.index('LABELS') + 1]
            labels.setdefault(words[0], []).extend(label for label in value.split(';') if label)
    return labels


def strip_options(arguments, options):
    """arguments without the given options and their values."""
    result = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
            continue
        if argument in options:
            skip = True
            continue
        result.append(argument)
    return result


def config_of(arguments):
    for i, argument in enumerate(arguments[:-1]):
        if argument == '-y':
            return arguments[i + 1]
    return None


def output_name(name, arguments):
    """CSV file name of an entry: its binary and config file names."""
    binary = name.split()[0]
    config = config_of(arguments)
    stem = Path(config).stem if config else 'default'
    return f'{binary}__{stem}.csv'


def plan_cache_file(args):
    """
    The plan cache file of the clients (--plan-cache-file), or None. By default it is in the
    output directory and named after the hipTensor library build (args.library_tag), so a
    rebuilt library selects its kernels again rather than keeping the earlier build's.
    """
    if args.plan_cache_file == 'none':
        return None
    if args.plan_cache_file:
        return Path(args.plan_cache_file).resolve()
    tag = getattr(args, 'library_tag', None)
    name = f'{Path(PLAN_CACHE).stem}_{tag}.bin' if tag else PLAN_CACHE
    return (Path(args.output_dir) / name).resolve()


def hiptensor_library(executable):
    """The hipTensor library a client loads (from ldd), or None."""
    try:
        text = subprocess.run(['ldd', executable], capture_output=True, text=True,
                              timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in text.splitlines():
        match = re.match(r'\s*libhiptensor\S*\s*=>\s*(\S+)', line)
        if match and Path(match.group(1)).exists():
            return Path(match.group(1)).resolve()
    return None


def library_tag(library):
    """A short tag of a library build: its path, size and modification time, which a
    rebuild changes."""
    stat = Path(library).stat()
    return hashlib.sha1(f'{library}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()[:12]


def client_options(args, output):
    """The options of a benchmark client for this script's output, timing, flushing and
    plan cache options."""
    options = ['-o', str(output), '--hot_runs', str(args.hot_runs), '--cold_runs',
               str(args.cold_runs), '--min_bench_ms', str(args.min_bench_ms)]
    if args.flush_batch_count > 1:
        options += ['--flush_batch_count', str(args.flush_batch_count)]
    elif args.flush_mb > 0:
        options += ['--flush_memory_size', str(int(args.flush_mb * 2**20))]
    if plan_cache_file(args):
        options += ['--plan_cache_file', str(plan_cache_file(args))]
    return options


def bench_command(executable, arguments, output, args):
    return ([executable] + strip_options(arguments, RUN_COUNT_OPTIONS) + ['-v', 'OFF']
            + client_options(args, output))


def bench_environment(args, prefix):
    """The process environment with the clock sampling and backend variables set."""
    env = dict(os.environ)
    if args.freq_all:
        env[f'{prefix}_BENCH_FREQ_ALL'] = '1'
    elif args.freq:
        env[f'{prefix}_BENCH_FREQ'] = '1'
    if getattr(args, 'backend', None):
        env['HIPTENSOR_BACKEND'] = args.backend
    return env


# ------------------------------------------------------------------------------------------
# GPU and manifest


def detect_arch():
    """gfx name of the first GPU, or None."""
    rocm = os.environ.get('ROCM_PATH', '/opt/rocm')
    for tool in ('rocm_agent_enumerator', 'amdgpu-arch'):
        candidates = [shutil.which(tool)] + [os.path.join(d, tool) for d in
                                             (f'{rocm}/bin', f'{rocm}/llvm/bin')]
        for executable in filter(None, candidates):
            try:
                output = subprocess.run([executable], capture_output=True, text=True,
                                        timeout=60).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            for word in output.split():
                if word.startswith('gfx') and word != 'gfx000':
                    return word
    return None


# Timing, flushing and clock options of a run, recorded in manifest.json. The GEMM baseline of
# a contraction is timed with the options its entry ran with.
RECORDED_OPTIONS = ('hot_runs', 'cold_runs', 'min_bench_ms', 'flush_batch_count', 'flush_mb',
                    'freq', 'freq_all')


def run_record(args, arch):
    """The GPU, options and environment of a run, stored with each of its entries."""
    environment = {key: value for key, value in os.environ.items()
                   if key.startswith(('HIPTENSOR_', 'TENSOR_BENCH_', 'HIP_VISIBLE',
                                       'ROCR_VISIBLE', 'CUDA_VISIBLE'))}
    if getattr(args, 'backend', None):
        environment['HIPTENSOR_BACKEND'] = args.backend
    return {
        'date': datetime.datetime.now().isoformat(timespec='seconds'),
        'arch': arch,
        'host': os.uname().nodename,
        'options': {**{name: getattr(args, name) for name in RECORDED_OPTIONS},
                    'plan_cache_file': str(plan_cache_file(args) or '')},
        'environment': environment,
    }


def write_manifest(out_dir, entries):
    """OUT/manifest.json: every entry run into OUT, with the run it came from."""
    manifest = {'arch': next((e['arch'] for e in reversed(entries) if e.get('arch')), None),
                'entries': entries}
    (Path(out_dir) / MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n')


def read_manifest(out_dir):
    path = Path(out_dir) / MANIFEST
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except ValueError:
        return {}


# ------------------------------------------------------------------------------------------
# run


def filter_entries(entries, regex):
    """The entries whose name or config matches regex (all without one); exits on none."""
    if regex:
        pattern = re.compile(regex)
        entries = [e for e in entries
                   if pattern.search(e[0]) or pattern.search(config_of(e[2]) or '')]
    if not entries:
        raise SystemExit('no benchmark entry matches')
    return entries


# Output of a client that lost the GPU: every later entry would fail the same way
GPU_LOST = re.compile(r'GPU Hang|HW Exception|no ROCm-capable device|hipErrorNoDevice')
# Suffix of the names of the bench-sweep entries, which run only when asked for
SWEEP_SUFFIX = ' bench-sweep'


def run_entries(args, entries, env, detect=detect_arch, command_for=bench_command):
    """
    Runs entries (name, executable, arguments, skip patterns) into args.output_dir: one CSV
    and log each, recorded in manifest.json. command_for(executable, arguments, output, args)
    gives an entry's command line. With args.dry_run, prints the commands only. Returns the
    number of entries that failed or did not run. When a client loses the GPU (a hang, or no
    device left), the remaining entries are recorded as not run and the run stops.
    """
    out_dir = Path(args.output_dir)
    if args.dry_run:
        for index, (name, executable, arguments, _) in enumerate(entries):
            command = command_for(executable, arguments, out_dir / output_name(name, arguments),
                                  args)
            print(f'[{index + 1}/{len(entries)}] {name}')
            print('  ' + ' '.join(shlex.quote(word) for word in command))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    record = run_record(args, detect())
    # Keep the entries of earlier runs into the same directory, so several runs (for example
    # one --binary run per client) make one result set. An entry run again replaces its
    # earlier record when it starts, and is marked running until it ends.
    manifest_entries = read_manifest(out_dir).get('entries', [])

    def record_entry(entry):
        for index, earlier in enumerate(manifest_entries):
            if earlier.get('name') == entry['name']:
                manifest_entries[index] = entry
                break
        else:
            manifest_entries.append(entry)
        write_manifest(out_dir, manifest_entries)

    failures = 0
    for index, (name, executable, arguments, skip) in enumerate(entries):
        output = out_dir / output_name(name, arguments)
        command = command_for(executable, arguments, output, args)
        log = output.with_suffix('.log')
        entry = {'name': name, 'command': ' '.join(shlex.quote(w) for w in command),
                 'status': 'running', 'log': log.name, **record}
        record_entry(entry)
        if output.exists():
            output.unlink()  # the clients append to an existing file
        print(f'[{index + 1}/{len(entries)}] {name}', flush=True)
        try:
            with open(log, 'w') as handle:
                returncode = subprocess.run(command, env=env, stdout=handle,
                                            stderr=subprocess.STDOUT).returncode
        except OSError as error:
            log.write_text(f'{error}\n')
            returncode = None
        text = log.read_text(errors='replace')
        if returncode is None:
            status = 'not run'
        elif any(re.search(re.escape(pattern), text) for pattern in skip):
            status = 'skipped'
        else:
            status = 'passed' if returncode == 0 else 'failed'
        entry.update(status=status, returncode=returncode)
        if output.exists():
            entry['csv'] = output.name
        lost = status == 'failed' and GPU_LOST.search(text)
        if lost:
            entry['status'] = status = 'failed (GPU lost)'
        record_entry(entry)
        if status != 'passed' and status != 'skipped':
            failures += 1
            print(f'  {status} (exit code {returncode}), see {log}', file=sys.stderr)
        elif status == 'skipped':
            print('  skipped: not supported on this GPU')
        if lost:
            rest = entries[index + 1:]
            for name_rest, _, arguments_rest, _ in rest:
                record_entry({'name': name_rest, 'status': 'not run', **record,
                              'log': output_name(name_rest, arguments_rest)[:-4] + '.log',
                              'reason': f'GPU lost in {name}'})
            failures += len(rest)
            print(f'GPU lost in {name} ({lost.group(0)}): {len(rest)} remaining entries not '
                  f'run. Check the GPU (amd-smi, dmesg) and rerun them, for example with '
                  f'--filter.', file=sys.stderr)
            args.gpu_lost = True
            break
    return failures


def command_run(args):
    bench_dir = Path(args.bench_dir)
    ctest_file = bench_dir / 'CTestTestfile.cmake'
    if not ctest_file.exists() and not args.binary:
        raise SystemExit(f'no {ctest_file}: pass --bench-dir <prefix>/bin/hiptensor/bench')
    if args.binary:
        # one entry: a test client and a config, outside the bench list
        if not args.config:
            raise SystemExit('--binary needs --config')
        executable = (bench_dir / '..' / '..' / args.binary).resolve()
        entries = [(f'{args.binary} custom {Path(args.config).stem}', str(executable),
                    ['-y', str(Path(args.config).resolve())],
                    ['HIPTENSOR_STATUS_ARCH_MISMATCH', 'unsupported host device'])]
    else:
        entries = parse_ctest_file(ctest_file)
        if args.label and args.label != 'all':
            labels = ctest_labels(ctest_file)
            entries = [e for e in entries if args.label in labels.get(e[0], [])]
        elif not args.label and not args.filter:
            # the size sweeps run only when asked for (--label bench-sweep or all, --filter)
            entries = [e for e in entries if not e[0].endswith(SWEEP_SUFFIX)]
    entries = filter_entries(entries, args.filter)
    if not args.plan_cache_file:
        library = next(filter(None, (hiptensor_library(e[1]) for e in entries[:1])), None)
        if library:
            args.library_tag = library_tag(library)
        else:
            print('cannot find the hipTensor library of the clients: the plan cache file '
                  f'{PLAN_CACHE} keeps its selections across library builds', file=sys.stderr)
    failures = run_entries(args, entries, bench_environment(args, 'HIPTENSOR'))
    if args.dry_run:
        return 0
    if getattr(args, 'gpu_lost', False):
        return 1
    gemm_code = command_gemm(args) if args.gemm_baseline != 'none' else 0
    return 1 if failures or gemm_code else 0


# ------------------------------------------------------------------------------------------
# GEMM baseline

# hipTensor data types -> BLAS client data types
BLAS_TYPES = {
    'HIPTENSOR_R_16F': 'f16_r', 'HIPTENSOR_R_16BF': 'bf16_r', 'HIPTENSOR_R_32F': 'f32_r',
    'HIPTENSOR_R_64F': 'f64_r', 'HIPTENSOR_C_32F': 'f32_c', 'HIPTENSOR_C_64F': 'f64_c',
}
BLAS_TYPE_BYTES = {'f16_r': 2, 'bf16_r': 2, 'f32_r': 4, 'f64_r': 8, 'f32_c': 8, 'f64_c': 16}
NONE_TYPES = ('NONE_TYPE', 'HIP_TYPE_NONE', '')
# (data type, hipTensor compute descriptor) -> compute type of the GEMM. Every tensor of the
# GEMM has the data type. 16-bit data accumulates in f32 with every 16-bit or f32 compute
# descriptor, as the BLAS libraries do. Other combinations (f64 data with an f32 compute
# type, f32 data with a 16-bit one) have no GEMM equivalent and get no baseline.
GEMM_COMPUTE = {
    ('f16_r', 'HIPTENSOR_COMPUTE_DESC_16F'): 'f32_r',
    ('f16_r', 'HIPTENSOR_COMPUTE_DESC_32F'): 'f32_r',
    ('bf16_r', 'HIPTENSOR_COMPUTE_DESC_16BF'): 'f32_r',
    ('bf16_r', 'HIPTENSOR_COMPUTE_DESC_32F'): 'f32_r',
    ('f32_r', 'HIPTENSOR_COMPUTE_DESC_32F'): 'f32_r',
    ('f64_r', 'HIPTENSOR_COMPUTE_DESC_64F'): 'f64_r',
    ('f32_c', 'HIPTENSOR_COMPUTE_DESC_C32F'): 'f32_c',
    ('f64_c', 'HIPTENSOR_COMPUTE_DESC_C64F'): 'f64_c',
}
# In order of preference: rocBLAS runs its GEMMs with hipBLASLt where hipBLASLt supports
# them and with its own kernels elsewhere, so it is the best baseline for every type.
GEMM_TOOLS = ('rocblas', 'hipblaslt', 'hipblas')
# Upper bound on the iterations of a GEMM run sized to --min-bench-ms
MAX_GEMM_ITERATIONS = 10000
GEMM_KEY_COLUMNS = ('TypeA', 'TypeB', 'TypeC', 'TypeD', 'TypeCompute', 'M', 'N', 'K', 'BetaZero')
GEMM_COLUMNS = GEMM_KEY_COLUMNS + ('Tool', 'GFlops', 'Us', 'Iterations', 'lowest-avg-freq',
                                   'avg-MCLK', 'Command')


def gemm_key(row):
    """Key of the GEMM baseline of a contraction row, or None."""
    shape = perf_model.gemm_shape(row)
    if shape is None or not all(shape):
        return None
    beta = perf_model.parse_float_list(row.get('Beta'))
    beta_zero = row.get('TypeC') in NONE_TYPES or not any(beta)
    return (row.get('TypeA'), row.get('TypeB'), row.get('TypeC'), row.get('TypeD'),
            row.get('TypeCompute'), str(shape[0]), str(shape[1]), str(shape[2]),
            str(int(beta_zero)))


def gemm_types(key):
    """(BLAS data type, BLAS compute type) of a GEMM key, or None when it has no GEMM."""
    type_a, type_b, type_c, type_d, compute = key[:5]
    types = {BLAS_TYPES.get(t) for t in (type_a, type_b, type_d)}
    if type_c not in NONE_TYPES:
        types.add(BLAS_TYPES.get(type_c))
    if len(types) != 1 or None in types:
        return None
    data_type = types.pop()
    compute_type = GEMM_COMPUTE.get((data_type, compute))
    return (data_type, compute_type) if compute_type else None


def find_tool(name, blas_bench_dir=None):
    executable = f'{name}-bench'
    for directory in filter(None, [blas_bench_dir, os.environ.get('ROCM_PATH') and
                                   os.path.join(os.environ['ROCM_PATH'], 'bin'),
                                   '/opt/rocm/bin']):
        candidate = Path(directory) / executable
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(executable)


# A GEMM client: name (the Tool column), executable, prefix of its clock variables
# (<prefix>_BENCH_FREQ) and style of its options: 'hipblaslt' (hipblaslt-bench's) or
# 'rocblas' (rocblas-bench's and hipblas-bench's).
GemmTool = collections.namedtuple('GemmTool', 'name executable env_prefix style')


def gemm_tool_names(args):
    return GEMM_TOOLS if args.gemm_baseline == 'auto' else (args.gemm_baseline,)


def find_gemm_tools(args):
    """The GemmTools of --gemm-baseline that are installed, in order of preference."""
    tools = []
    for name in gemm_tool_names(args):
        executable = find_tool(name, args.blas_bench_dir)
        if executable:
            tools.append(GemmTool(name, executable, name.upper(),
                                  'hipblaslt' if name == 'hipblaslt' else 'rocblas'))
    return tools


def gemm_command(style, executable, key, args, iterations):
    """
    Command line of one GEMM with options of the given style (see GemmTool), or None when
    the tool does not support its types.
    """
    types = gemm_types(key)
    if types is None:
        return None
    data_type, compute_type = types
    m, n, k, beta_zero = key[5:]
    beta = '0' if beta_zero == '1' else '1'
    common = ['-m', m, '-n', n, '-k', k, '--alpha', '1', '--beta', beta,
              '-i', str(iterations), '-j', str(max(1, args.cold_runs))]
    if style == 'hipblaslt':
        if data_type.endswith('_c'):
            return None  # no complex compute type
        command = [executable, '--transA', 'N', '--transB', 'N',
                   '--a_type', data_type, '--b_type', data_type, '--c_type', data_type,
                   '--d_type', data_type, '--compute_type', compute_type,
                   '--use_gpu_timer', 'true'] + common
        # hipblaslt-bench rotates through operand copies of --rotating MB
        rotating_mb = 0
        if args.flush_batch_count > 1:
            gemm_bytes = BLAS_TYPE_BYTES[data_type] * (int(m) * int(k) + int(k) * int(n)
                                                       + 2 * int(m) * int(n))
            rotating_mb = -(-args.flush_batch_count * gemm_bytes // 2**20)
        elif args.flush_mb > 0:
            rotating_mb = max(1, math.ceil(args.flush_mb))
        if rotating_mb:
            command += ['--rotating', str(rotating_mb)]
        return command
    command = [executable, '-f', 'gemm_ex', '--transposeA', 'N', '--transposeB', 'N',
               '--a_type', data_type, '--b_type', data_type, '--c_type', data_type,
               '--d_type', data_type, '--compute_type', compute_type,
               '--lda', m, '--ldb', k, '--ldc', m, '--ldd', m] + common
    if args.flush_batch_count > 1:
        command += ['--flush_batch_count', str(args.flush_batch_count)]
    elif args.flush_mb > 0:
        command += ['--flush_memory_size', str(int(args.flush_mb * 2**20))]
    return command


def parse_bench_output(text):
    """
    The result of a BLAS client run: the values of the line after the last header line
    that holds a '*-Gflops' column (hipblaslt-bench prefixes both lines with '[0]:').
    Returns a dict of column -> value, or None.
    """
    lines = [re.sub(r'^\s*\[\d+\]:', '', line).strip() for line in text.splitlines()]
    result = None
    for i, line in enumerate(lines):
        header = [field.strip() for field in line.split(',')]
        if not any(field.endswith('-Gflops') for field in header):
            continue
        for values_line in lines[i + 1:]:
            values = [field.strip() for field in values_line.split(',')]
            if len(values) == len(header):
                result = dict(zip(header, values))
                break
    return result


def run_gemm(key, args, tools, failures, unsupported):
    """
    (tool, GFLOP/s, microseconds, iterations, sclk, mclk, command) of the first of tools
    (GemmTools) that runs a GEMM, or None. A first run times one call; a second run, when the
    first one is shorter than --min-bench-ms, uses enough iterations to reach it, as the
    hipTensor clients do; when the second run fails, the first one's values are kept.
    failures collects the first failure of every tool, and unsupported counts the shapes a
    tool cannot run.
    """
    for tool in tools:
        env = bench_environment(args, tool.env_prefix)
        iterations = max(1, args.hot_runs)
        result = None  # (values, iterations, command) of the last run that succeeded
        for attempt in range(2):
            command = gemm_command(tool.style, tool.executable, key, args, iterations)
            if command is None:
                unsupported[tool.name] = unsupported.get(tool.name, 0) + 1
                break
            try:
                status = subprocess.run(command, env=env, capture_output=True,
                                        text=True, timeout=args.gemm_timeout)
            except (OSError, subprocess.TimeoutExpired) as error:
                failures.setdefault(tool.name, (command, str(error)))
                break
            values = parse_bench_output(status.stdout) if status.returncode == 0 else None
            if not values:
                failures.setdefault(tool.name,
                                  (command, (status.stderr or status.stdout)[-2000:]))
                break
            result = (values, iterations, command)
            us = perf_model.number(values, 'us')
            if attempt == 0 and us and us * iterations < args.min_bench_ms * 1000:
                iterations = min(MAX_GEMM_ITERATIONS,
                                 max(iterations, int(-(-args.min_bench_ms * 1000 // us))))
                continue
            break
        if result:
            values, iterations, command = result
            gflops = next((v for c, v in values.items() if c.endswith('-Gflops')), '')
            return (tool.name, gflops, values.get('us', ''), str(iterations),
                    values.get('lowest-avg-freq', ''), values.get('avg-MCLK', ''),
                    ' '.join(shlex.quote(w) for w in command))
    return None


def result_entries(out_dir):
    """
    (CSV, manifest entry) of the results of a results directory: the CSVs of the manifest's
    entries when there is a manifest, so the CSVs of an earlier run with other entries are left
    out; else every CSV, with no entry (None).
    """
    out_dir = Path(out_dir)
    entries = read_manifest(out_dir).get('entries')
    if entries:
        return [(out_dir / e['csv'], e) for e in entries
                if e.get('csv') and (out_dir / e['csv']).exists()]
    return [(p, None) for p in sorted(out_dir.glob('*.csv')) if p.name != GEMM_BASELINE]


def result_files(out_dir):
    """The result CSVs of a results directory (see result_entries)."""
    return [path for path, _ in result_entries(out_dir)]


def contraction_rows(out_dir):
    """(row, manifest entry or None) of the measured contractions of a results directory."""
    for path, entry in result_entries(out_dir):
        operation, rows = perf_model.read_results(path)
        if operation == perf_model.CONTRACTION:
            yield from ((row, entry) for row in rows if perf_model.is_measured(row))


def entry_args(args, entry):
    """args with the timing, flushing and clock options entry (a manifest entry) ran with."""
    options = (entry or {}).get('options') or {}
    merged = argparse.Namespace(**vars(args))
    for name in RECORDED_OPTIONS:
        if options.get(name) is not None:
            setattr(merged, name, options[name])
    return merged


def gemm_options(out_dir):
    """
    {gemm key: manifest entry or None} of the contractions of a results directory: the entry
    whose options time the key's GEMM. A shape measured by entries with different options
    takes those of the latest entry, with a warning.
    """
    entries = {}
    for row, entry in contraction_rows(out_dir):
        key = gemm_key(row)
        if not key:
            continue
        if key in entries:
            earlier = entries[key]
            options = lambda e: (e or {}).get('options')  # noqa: E731
            if options(earlier) != options(entry):
                print(f'M={key[5]} N={key[6]} K={key[7]} {key[0]} was measured with different '
                      'options; its GEMM uses those of the latest run', file=sys.stderr)
            if (earlier or {}).get('date', '') > (entry or {}).get('date', ''):
                continue
        entries[key] = entry
    return entries


def command_gemm(args, tools=None):
    """
    Writes OUT/gemm_baseline.csv with tools (GemmTools; by default the BLAS clients of
    --gemm-baseline), timing each GEMM with the options of the contraction's entry (args'
    for results without a manifest). Returns 1 when no shape gets a baseline, else 0; the
    earlier OUT/gemm_baseline.csv is then kept.
    """
    out_dir = Path(args.output_dir)
    entries = gemm_options(out_dir)
    keys = sorted(entries)
    if not keys:
        print('no measured contraction in', out_dir)
        return 0
    if tools is None:
        tools = find_gemm_tools(args)
        if not tools:
            names = ', '.join(t + '-bench' for t in gemm_tool_names(args))
            print(f'no GEMM baseline: none of {names} found '
                  f'(--blas-bench-dir, $ROCM_PATH/bin, /opt/rocm/bin, PATH)', file=sys.stderr)
            return 1

    # Written to a temporary file that replaces the earlier baseline only when a GEMM ran, so
    # a failed or interrupted run keeps it.
    output = out_dir / GEMM_BASELINE
    partial = out_dir / (GEMM_BASELINE + '.tmp')
    done = 0
    no_equivalent = 0
    failures = {}
    unsupported = {}
    try:
        with open(partial, 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(GEMM_COLUMNS)
            for i, key in enumerate(keys):
                if gemm_types(key) is None:
                    no_equivalent += 1
                    continue
                print(f'[gemm {i + 1}/{len(keys)}] M={key[5]} N={key[6]} K={key[7]} {key[0]} '
                      f'{key[4]}', flush=True)
                result = run_gemm(key, entry_args(args, entries[key]), tools, failures,
                                  unsupported)
                if result is not None:
                    writer.writerow(key + result)
                    done += 1
        succeeded = done or no_equivalent == len(keys)
        if succeeded:
            os.replace(partial, output)
    finally:
        if partial.exists():
            partial.unlink()
    if succeeded:
        print(f'wrote {output}: {done} of {len(keys)} shapes'
              + (f', {no_equivalent} with no GEMM of the same types' if no_equivalent else ''))
    else:
        print(f'no GEMM ran: {output} is unchanged', file=sys.stderr)
    for tool, count in unsupported.items():
        print(f'{count} shapes unsupported by {tool} (complex data)')
    for tool, (command, message) in failures.items():
        print(f'{tool} failed on at least one shape, for example:\n  '
              + ' '.join(shlex.quote(w) for w in command) + '\n  '
              + '\n  '.join(message.strip().splitlines()[-5:]), file=sys.stderr)
    return 0 if succeeded else 1


def read_gemm_baseline(out_dir):
    """{gemm key: row} of OUT/gemm_baseline.csv."""
    path = Path(out_dir) / GEMM_BASELINE
    if not path.exists():
        return {}
    with open(path, newline='') as handle:
        return {tuple(row[c] for c in GEMM_KEY_COLUMNS): row for row in csv.DictReader(handle)}


# ------------------------------------------------------------------------------------------


def add_run_options(parser, clock_prefix='HIPTENSOR'):
    """
    Output, timing, flushing, clock and GEMM timeout options; clock_prefix names the clock
    variables.
    """
    parser.add_argument('--output-dir', required=True, help='directory of the result CSVs')
    parser.add_argument('--hot-runs', dest='hot_runs', type=int, default=5,
                        help='timed calls per problem, at least (default 5)')
    parser.add_argument('--cold-runs', dest='cold_runs', type=int, default=1,
                        help='untimed calls before them (default 1)')
    parser.add_argument('--min-bench-ms', dest='min_bench_ms', type=float, default=100,
                        help='keep timing until the calls add up to this time (default 100 ms,'
                             ' long enough for the clocks to be sampled)')
    flush = parser.add_mutually_exclusive_group()
    flush.add_argument('--flush-batch-count', dest='flush_batch_count', type=int, default=1,
                       help='cycle through this many copies of the operands')
    flush.add_argument('--flush-mb', dest='flush_mb', type=float, default=0,
                       help='cycle through copies of the operands that add up to this size '
                            '(MiB); make it about twice the L2 plus memory-side cache')
    freq = parser.add_mutually_exclusive_group()
    freq.add_argument('--freq', action='store_true',
                      help=f'report the clocks of each result ({clock_prefix}_BENCH_FREQ)')
    freq.add_argument('--freq-all', dest='freq_all', action='store_true',
                      help=f'report the engine clock of every XCD ({clock_prefix}_BENCH_FREQ_ALL)')
    parser.add_argument('--plan-cache-file', dest='plan_cache_file',
                        help='plan cache file of the contractions, which keeps the kernels '
                             'selected by earlier runs (default: plan_cache_<build>.bin in the '
                             'output directory, one per hipTensor library build; none: select '
                             'every kernel again)')
    parser.add_argument('--gemm-timeout', dest='gemm_timeout', type=float, default=600,
                        help='seconds per GEMM run (default 600)')


def add_common_options(parser):
    add_run_options(parser)
    parser.add_argument('--gemm-baseline', dest='gemm_baseline', default='auto',
                        choices=('auto', 'none') + GEMM_TOOLS,
                        help='tool for the GEMM baseline of the contractions (default auto: '
                             'the first of rocblas, hipblaslt, hipblas that runs a shape)')
    parser.add_argument('--blas-bench-dir', dest='blas_bench_dir',
                        help='directory of hipblaslt-bench, rocblas-bench or hipblas-bench '
                             '(default: $ROCM_PATH/bin, /opt/rocm/bin, PATH)')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    run = commands.add_parser('run', help='run the benchmarks (and the GEMM baseline)')
    run.add_argument('--bench-dir', default=str(Path(__file__).resolve().parent.parent),
                     help='directory of the bench CTestTestfile.cmake '
                          '(default: the parent of this script, <prefix>/bin/hiptensor/bench)')
    run.add_argument('--filter', help='regular expression on the entry names and configs')
    run.add_argument('--label', help='run the entries with this CTest label (e.g. bench-quick, '
                                     'bench-sweep), or all of them with "all" (default: every '
                                     'entry but the bench-sweep ones)')
    run.add_argument('--binary', help='run this test client (in <prefix>/bin) with --config '
                                      'instead of the bench entries')
    run.add_argument('--config', help='YAML config for --binary')
    run.add_argument('--backend', help='HIPTENSOR_BACKEND for the runs (auto, ck or rocke)')
    run.add_argument('--dry-run', action='store_true', help='print the commands only')
    add_common_options(run)

    gemm = commands.add_parser('gemm', help='run the GEMM baseline of existing results')
    add_common_options(gemm)

    args = parser.parse_args(argv)
    if args.command == 'run':
        return command_run(args)
    return command_gemm(args)


if __name__ == '__main__':
    sys.exit(main())
