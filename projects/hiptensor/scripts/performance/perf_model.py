# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Performance model for the CSV results of the hipTensor benchmark clients.

The clients already report, per problem, the FLOPs (contractions only), the bytes moved,
the footprint of the operands, a problem class, the operand copies of cache flushing and,
with HIPTENSOR_BENCH_FREQ, the clocks sampled while the problem ran. This module reads
those rows and computes:

- the roofline ceiling of each result, min(compute peak, intensity x bandwidth) for a
  contraction and the bandwidth for the memory-bound operations, from a machine
  description, optionally scaled to the clocks the result ran at;
- the fraction of the ceiling a result reaches;
- whether a result was cache-resident (its operands, copies included, fit in the caches);
- the GEMM of the same M, N and K as a contraction (the TCCG upper bound).

The same CSV columns are written by tensor-benchmark, so its results use this module too.
Only the standard library is used.
"""

import csv
import math
import re
import sys
from pathlib import Path

# Operations, from the columns of the CSV header
CONTRACTION = 'contraction'
PERMUTE = 'permute'
BINARY = 'binary'
TRINARY = 'trinary'
REDUCTION = 'reduction'
OPERATIONS = (CONTRACTION, PERMUTE, BINARY, TRINARY, REDUCTION)

# Columns that report a measurement rather than describe the problem
RESULT_COLUMNS = {
    'ElapsedMs', 'Problem Size(GFlops)', 'TFlops/s', 'TotalGBytes', 'GBytes/s', 'Result',
    'Backend', 'KernelName', 'PlanMs', 'MedianMs', 'MinMs', 'MaxMs', 'StdevMs', 'Iterations',
    'FootprintBytes', 'ProblemClass', 'OperandCopies', 'LogLevel',
}
# Other spellings of the columns, as tensor-benchmark writes them
COLUMN_ALIASES = {'Problem Size (GFlops)': 'Problem Size(GFlops)', 'Total GBytes': 'TotalGBytes'}
CLOCK_COLUMN = re.compile(r'^(lowest-avg-freq|lowest-median-freq|avg-MCLK|median-MCLK|'
                          r'avg-freq_\d+|median-freq_\d+)$')

# Compute descriptors of a contraction -> key of the compute peak. Complex contractions
# count real FLOPs (8 per complex multiply-add), so they use the real peak of their width.
PEAK_KEYS = ('f16', 'bf16', 'f32', 'f64')
COMPUTE_PEAK_KEY = {
    'HIPTENSOR_COMPUTE_DESC_16F': 'f16',
    'HIPTENSOR_COMPUTE_DESC_16BF': 'bf16',
    'HIPTENSOR_COMPUTE_DESC_32F': 'f32',
    'HIPTENSOR_COMPUTE_DESC_64F': 'f64',
    'HIPTENSOR_COMPUTE_DESC_C32F': 'f32',
    'HIPTENSOR_COMPUTE_DESC_C64F': 'f64',
}
# Data types -> short names. 16-bit data runs on the 16-bit matrix instructions whatever the
# compute type (an f32 compute type accumulates in f32), so it uses the 16-bit peak.
DATA_TYPE_NAMES = {
    'HIPTENSOR_R_16F': 'f16', 'HIPTENSOR_R_16BF': 'bf16', 'HIPTENSOR_R_32F': 'f32',
    'HIPTENSOR_R_64F': 'f64', 'HIPTENSOR_C_32F': 'cf32', 'HIPTENSOR_C_64F': 'cf64',
}
SIXTEEN_BIT_PEAK_KEYS = ('f16', 'bf16')
COMPUTE_NAMES = {
    'HIPTENSOR_COMPUTE_DESC_16F': 'f16', 'HIPTENSOR_COMPUTE_DESC_16BF': 'bf16',
    'HIPTENSOR_COMPUTE_DESC_32F': 'f32', 'HIPTENSOR_COMPUTE_DESC_64F': 'f64',
    'HIPTENSOR_COMPUTE_DESC_C32F': 'cf32', 'HIPTENSOR_COMPUTE_DESC_C64F': 'cf64',
}

# Memory bandwidth in GB/s of the parts whose gfx name identifies one product. Pass the
# bandwidth of any other part with --gbps or a machine file.
GBPS_BY_ARCH = {
    'gfx90a': 1600,
    'gfx942': 5300,
    'gfx950': 8000,
}

# A result is cache-resident when its operands, all copies included, are smaller than this
# many times the caches the operands can stay in (L2 plus a memory-side cache).
CACHE_RESIDENT_FACTOR = 2


def detect_operation(header):
    """The operation of a CSV header (list of column names), or None."""
    columns = set(header)
    if 'Modes' in columns:
        return CONTRACTION
    if 'OperatorReduce' in columns:
        return REDUCTION
    if 'PermutedOrder' in columns:
        if 'Gamma' in columns:
            return TRINARY if 'Beta' in columns else BINARY
        return PERMUTE
    return None


_WARNED = set()  # result files already warned about, to warn once per file


def read_results(path):
    """(operation, rows) of a result CSV; rows are dicts of stripped strings."""
    with open(path, newline='') as handle:
        reader = csv.reader(handle)
        header = None
        rows = []
        skipped = 0
        for fields in reader:
            fields = [field.strip() for field in fields]
            if not fields or all(field == '' for field in fields):
                continue
            names = [COLUMN_ALIASES.get(field, field) for field in fields]
            if header is None:
                header = names
                continue
            if names == header:  # a header repeated by a later run appended to the file
                continue
            if len(fields) != len(header):
                skipped += 1
                continue
            rows.append(dict(zip(header, fields)))
    if skipped and str(path) not in _WARNED:
        _WARNED.add(str(path))
        print(f'{path}: {skipped} rows do not have the columns of the header (results of '
              f'runs with other options appended to the file?); they are left out',
              file=sys.stderr)
    if header is None:
        return None, []
    return detect_operation(header), rows


def number(row, column, default=None):
    """A numeric column of a row, or default when it is missing or not a number."""
    try:
        value = float(row.get(column, ''))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def is_measured(row):
    """
    True for a row with a timing (not SKIPPED, FAILED or n/a): Result BENCH or PASSED, or
    <library>_BENCH as tensor-benchmark writes it.
    """
    result = row.get('Result') or ''
    return (result == 'PASSED' or result.endswith('BENCH')) and number(row, 'ElapsedMs', 0) > 0


# Columns that choose how a library solves a problem rather than describe the problem
SELECTION_COLUMNS = {'Algorithm', 'WorkSizePreference'}


def problem_key(row):
    """
    The columns that describe a row's problem, to match it across result sets, also of other
    libraries: column names in lower case and values with their spacing normalized, without the
    measurement and selection columns.
    """
    return tuple(sorted(
        (column.lower(), re.sub(r'\s+', ' ', re.sub(r'([\[(])\s+|\s+([\])])', r'\1\2', value)))
        for column, value in row.items()
        if column not in RESULT_COLUMNS and column not in SELECTION_COLUMNS
        and not CLOCK_COLUMN.match(column)))


def parse_int_lists(text):
    """'[[16 8 24] [12 24] [16 8 12]]' -> [[16, 8, 24], [12, 24], [16, 8, 12]]"""
    groups = re.findall(r'\[([^\[\]]*)\]', text or '')
    return [[int(value) for value in group.split()] for group in groups]


def parse_float_list(text):
    """'[0.7 0.2] ' -> [0.7, 0.2]; a bare number gives a one-element list."""
    values = []
    for word in (text or '').replace('[', ' ').replace(']', ' ').split():
        try:
            values.append(float(word))
        except ValueError:
            pass
    return values


def gemm_shape(row):
    """
    (M, N, K) of the GEMM with the same free and contracted extents as a contraction row:
    M is the product of the extents of A's free modes, N of B's and K of the contracted
    modes. None when the row cannot be parsed or has a batched mode (in A, B and D).
    """
    lengths = parse_int_lists(row.get('Lengths'))
    modes = parse_int_lists(row.get('Modes'))
    if len(lengths) < 3 or len(modes) < 3:
        return None
    extents = {}
    for tensor_modes, tensor_lengths in zip(modes[:3], lengths[:3]):
        if len(tensor_modes) != len(tensor_lengths):
            return None
        extents.update(zip(tensor_modes, tensor_lengths))
    mode_a, mode_b, mode_d = (set(m) for m in modes[:3])
    if mode_a & mode_b & mode_d:
        return None  # a batched mode: no single GEMM of the same size
    m = math.prod(extents[x] for x in mode_a & mode_d - mode_b)
    n = math.prod(extents[x] for x in mode_b & mode_d - mode_a)
    k = math.prod(extents[x] for x in mode_a & mode_b - mode_d)
    return m, n, k


def data_type(row):
    """Short name of a row's (first input) data type, e.g. 'f16' or 'cf32'; or None."""
    return DATA_TYPE_NAMES.get(row.get('TypeA') or row.get('TypeIn'))


def peak_key(row):
    """
    Key of the compute peak of a row: the 16-bit data type for 16-bit data (with a 16-bit or
    f32 compute type), else the key of the compute type (complex types use the real peak of
    their width).
    """
    data = data_type(row)
    if data in SIXTEEN_BIT_PEAK_KEYS:
        return data
    return COMPUTE_PEAK_KEY.get(row.get('TypeCompute'))


def series_key(row):
    """
    The data and compute types of a row, to group results in charts: the data type, with
    the compute type when it differs, e.g. 'f32', 'cf32' or 'f16-compute-f32'.
    """
    data = data_type(row) or 'unknown'
    compute = COMPUTE_NAMES.get(row.get('TypeCompute'))
    return data if compute in (None, data) else f'{data}-compute-{compute}'


def curve_size(operation, row):
    """
    Size of a row's problem, for the x axis of a performance curve: the equivalent GEMM size
    (M N K)^(1/3) of a contraction (None with a batched mode), the bytes moved by the other
    operations (None when unknown).
    """
    if operation == CONTRACTION:
        shape = gemm_shape(row)
        return math.prod(shape) ** (1.0 / 3.0) if shape and all(shape) else None
    moved = number(row, 'TotalGBytes')
    return moved * 1e9 if moved else None


def grid_axes(operation, row):
    """
    (x, y) of a row in a two-dimensional heatmap, or None:
    - contraction: (sqrt(M N), K) of its GEMM shape;
    - rank-2 permute, binary or trinary: the extents of modes 0 and 1;
    - rank-2 reduction: (kept extent, reduced extent).
    """
    if operation == CONTRACTION:
        shape = gemm_shape(row)
        if not shape or not all(shape):
            return None
        m, n, k = shape
        return math.sqrt(m * n), k
    lengths = parse_int_lists(row.get('Lengths'))
    if not lengths or len(lengths[0]) != 2:
        return None
    extents = lengths[0]
    if operation == REDUCTION:
        kept = [int(v) for v in parse_float_list(row.get('ReOrder'))]
        if len(kept) != 1 or kept[0] not in (0, 1):
            return None
        return extents[kept[0]], extents[1 - kept[0]]
    return extents[0], extents[1]


def row_clocks(row):
    """
    (engine clock, memory clock) in MHz sampled while a row ran, None for each one missing.
    The engine clock is the slowest XCD's: lowest-avg-freq, or the lowest avg-freq_<i>.
    """
    sclk = number(row, 'lowest-avg-freq')
    if sclk is None:
        per_xcd = [number(row, column) for column in row if column.startswith('avg-freq_')]
        per_xcd = [value for value in per_xcd if value]
        sclk = min(per_xcd) if per_xcd else None
    mclk = number(row, 'avg-MCLK')
    return (sclk if sclk else None), (mclk if mclk else None)


class Machine:
    """
    Machine description for the ceilings: memory bandwidth (GB/s), compute peaks (GFLOP/s
    per key of PEAK_KEYS), the clocks they are quoted at (MHz), the cache sizes (MiB) and
    the number of compute partitions they are split across.
    """

    def __init__(self, gbps=None, peak_gflops=None, sclk_peak_mhz=None, mclk_max_mhz=None,
                 l2_mb=None, mall_mb=None, partitions=1, name=None, vector_peak_gflops=None):
        self.gbps = gbps
        self.peak_gflops = dict(peak_gflops or {})
        # vector (non-matrix) peaks: the compute roof of elementwise operations and reductions
        self.vector_peak_gflops = dict(vector_peak_gflops or {})
        self.sclk_peak_mhz = sclk_peak_mhz
        self.mclk_max_mhz = mclk_max_mhz
        self.l2_mb = l2_mb
        self.mall_mb = mall_mb
        self.partitions = max(1, int(partitions or 1))
        self.name = name
        for key in list(self.peak_gflops) + list(self.vector_peak_gflops):
            if key not in PEAK_KEYS:
                raise ValueError(f"unknown peak key '{key}', expected one of {PEAK_KEYS}")

    @classmethod
    def from_dict(cls, data, name=None):
        data = data or {}
        return cls(gbps=data.get('gbps'), peak_gflops=data.get('peak_gflops'),
                   sclk_peak_mhz=data.get('sclk_peak_mhz'),
                   mclk_max_mhz=data.get('mclk_max_mhz'), l2_mb=data.get('l2_mb'),
                   mall_mb=data.get('mall_mb'), partitions=data.get('partitions', 1),
                   name=data.get('name', name),
                   vector_peak_gflops=data.get('vector_peak_gflops'))

    def cache_mb(self):
        """MiB of cache operands can stay in, or None when unknown."""
        if self.l2_mb is None:
            return None
        return float(self.l2_mb) + float(self.mall_mb or 0)

    def scales(self, row, clock_scale=None, mclk_scale=None):
        """
        (compute scale, bandwidth scale) for a row: the explicit scales when given, else
        the row's sampled clocks over the reference clocks when both are known, else 1.
        """
        sclk, mclk = row_clocks(row)
        if clock_scale is None:
            clock_scale = sclk / self.sclk_peak_mhz if sclk and self.sclk_peak_mhz else 1.0
        if mclk_scale is None:
            mclk_scale = mclk / self.mclk_max_mhz if mclk and self.mclk_max_mhz else 1.0
        return clock_scale, mclk_scale

    def bandwidth(self, row=None, mclk_scale=None):
        """Bandwidth ceiling in GB/s, scaled to the row's memory clock; None when unknown."""
        if not self.gbps:
            return None
        scale = self.scales(row or {}, 1.0, mclk_scale)[1]
        return self.gbps * scale / self.partitions

    def peak(self, key, row=None, clock_scale=None, vector=False):
        """
        Compute peak in GFLOP/s for a key (the vector peak with vector), scaled to the row's
        engine clock; or None.
        """
        peak = (self.vector_peak_gflops if vector else self.peak_gflops).get(key)
        if not peak:
            return None
        scale = self.scales(row or {}, clock_scale, 1.0)[0]
        return peak * scale / self.partitions


def result_metrics(operation, row, machine=None, clock_scale=None, mclk_scale=None):
    """
    Measurements and ceilings of a measured row, as a dict:
    gflops, gbps, intensity (FLOP/byte, None without FLOPs or bytes), peak_key, ceiling and
    efficiency (in GFLOP/s for a contraction, GB/s otherwise; None without a machine
    description), footprint, copies and cache_resident (None when the cache size is
    unknown).
    """
    metrics = {
        'gflops': number(row, 'TFlops/s', 0.0) * 1000.0,
        'gbps': number(row, 'GBytes/s', 0.0),
        'footprint': number(row, 'FootprintBytes'),
        'copies': int(number(row, 'OperandCopies', 1) or 1),
        'intensity': None,
        'peak_key': None,
        'ceiling': None,
        'efficiency': None,
        'cache_resident': None,
    }
    flops = number(row, 'Problem Size(GFlops)', 0.0) * 1e9
    bytes_moved = number(row, 'TotalGBytes', 0.0) * 1e9

    machine = machine or Machine()
    metrics['peak_key'] = peak_key(row)
    if bytes_moved > 0 and flops > 0:
        metrics['intensity'] = flops / bytes_moved
    if operation == CONTRACTION:
        terms = []
        bandwidth = machine.bandwidth(row, mclk_scale)
        if bandwidth and metrics['intensity']:
            terms.append(metrics['intensity'] * bandwidth)
        peak = machine.peak(metrics['peak_key'], row, clock_scale) if metrics['peak_key'] else None
        if peak:
            terms.append(peak)
        if terms:
            metrics['ceiling'] = min(terms)
            metrics['efficiency'] = metrics['gflops'] / metrics['ceiling']
    else:
        bandwidth = machine.bandwidth(row, mclk_scale)
        if bandwidth:
            metrics['ceiling'] = bandwidth
            metrics['efficiency'] = metrics['gbps'] / bandwidth

    cache_mb = machine.cache_mb()
    if cache_mb is not None and metrics['footprint']:
        metrics['cache_resident'] = (metrics['footprint'] * metrics['copies']
                                     < CACHE_RESIDENT_FACTOR * cache_mb * 2**20)
    return metrics


def parse_peak_gflops(text):
    """'f32=100000,f64=2000' -> {'f32': 100000.0, 'f64': 2000.0}"""
    peaks = {}
    for item in (text or '').split(','):
        if not item.strip():
            continue
        key, _, value = item.partition('=')
        key = key.strip()
        if key not in PEAK_KEYS:
            raise ValueError(f"unknown peak key '{key}', expected one of {PEAK_KEYS}")
        peaks[key] = float(value)
    return peaks


def load_machine(machine_file=None, arch=None, gbps=None, peak_gflops=None, l2_mb=None,
                 mall_mb=None, sclk_peak_mhz=None, mclk_max_mhz=None, partitions=None):
    """
    Machine description from a YAML machine file, overridden by the explicit values; the
    bandwidth defaults to GBPS_BY_ARCH for the given arch.
    """
    data = {}
    if machine_file:
        import yaml  # only needed with a machine file
        data = yaml.safe_load(Path(machine_file).read_text()) or {}
    machine = Machine.from_dict(data, name=data.get('name') or arch)
    if gbps is not None:
        machine.gbps = gbps
    if machine.gbps is None and arch in GBPS_BY_ARCH:
        machine.gbps = GBPS_BY_ARCH[arch]
    if peak_gflops:
        machine.peak_gflops.update(peak_gflops)
    for attribute, value in (('l2_mb', l2_mb), ('mall_mb', mall_mb),
                             ('sclk_peak_mhz', sclk_peak_mhz), ('mclk_max_mhz', mclk_max_mhz)):
        if value is not None:
            setattr(machine, attribute, value)
    if partitions is not None:
        machine.partitions = max(1, int(partitions))
    return machine


def geometric_mean(values):
    values = [value for value in values if value and value > 0]
    if not values:
        return None
    return math.exp(sum(math.log(value) for value in values) / len(values))
