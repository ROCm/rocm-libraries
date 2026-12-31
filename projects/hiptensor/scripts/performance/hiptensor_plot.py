#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Plots the results of hiptensor_bench.py (or of any CSVs the hipTensor benchmark clients or
tensor-benchmark write).

  hiptensor_plot.py report RESULTS_DIR [machine options]
      Writes to RESULTS_DIR/plots, each chart with a CSV of the values it shows, one chart
      per operation and data type (<series>, e.g. f32, cf32 or f16-compute-f32):
        roofline_<op>_<series>.png   GFLOP/s against arithmetic intensity, under the compute
                                     peak and the bandwidth ceiling
        perf_<op>_<series>.png       GFLOP/s (contractions) or GB/s against the problem size:
                                     a line per layout measured at several sizes, colored by
                                     problem class, with the ceiling and, for contractions,
                                     the GEMMs of the same M, N and K
        heatmap_<op>_<series>_<class>_ceiling.png / _gemm.png
                                     % of the ceiling (and contraction over GEMM) on a grid of
                                     two problem dimensions: sqrt(M N) x K for contractions,
                                     the two extents of rank-2 elementwise operations, and
                                     kept x reduced extents of rank-2 reductions
        efficiency_<op>.png          % of the ceiling by data type and problem class, with
                                     worst_<op>.csv: the results furthest from their ceiling
        summary.csv                  per operation, data type and class: median and lowest %
                                     of the ceiling, geometric mean of the ratio to GEMM
      GEMM curves and heatmaps need gemm_baseline.csv (hiptensor_bench.py gemm).

  hiptensor_plot.py compare RESULTS_A RESULTS_B [--per-clock]
      Writes RESULTS_A/compare_<B>/speedup_<op>.png and .csv: B's time over A's time for
      every problem both ran (above 1: A is faster). With --per-clock, each time is
      multiplied by the engine clock its result ran at (needs HIPTENSOR_BENCH_FREQ results).

The ceilings come from a machine description (--machine-file and the options below). Each
result's ceiling is scaled to the clocks the result ran at when the results have clock
columns and the machine description has the reference clocks. Results whose operands,
copies included, are smaller than twice the caches (--l2-mb, --mall-mb) are drawn hollow:
they measure cache rather than memory bandwidth.
"""

import argparse
import collections
import csv
import math
import re
import statistics
import sys
from pathlib import Path

try:
    import matplotlib
except ImportError:
    sys.exit('hiptensor_plot.py needs matplotlib (for example: python3 -m pip install matplotlib)')

matplotlib.use('Agg')
import matplotlib.colors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import ticker  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hiptensor_bench  # noqa: E402
import perf_model  # noqa: E402

# Problem classes of each operation, in a fixed order: a class keeps its color and marker
# in every chart, whichever classes a chart shows.
CLASSES = {
    perf_model.CONTRACTION: ('canonical', 'gemm-transposed', 'interleaved', 'stride1-conflict',
                             'other'),
    perf_model.PERMUTE: ('identity', 'stride1-kept', 'reversed', 'general'),
    perf_model.BINARY: ('identity', 'stride1-kept', 'reversed', 'general'),
    perf_model.TRINARY: ('identity', 'stride1-kept', 'reversed', 'general'),
    perf_model.REDUCTION: ('full', 'fastest-kept', 'fastest-reduced'),
}
# Categorical palette, validated for color vision deficiencies on the light surface; the
# markers give every class a second encoding.
SERIES_COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#6250d6')
SERIES_MARKERS = ('o', 's', '^', 'D', 'v', 'P')
MUTED = '#898781'
TEXT = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
SURFACE = '#fcfcfb'
GRID = '#e4e3df'
CEILING = '#52514e'

# A layout measured at this many sizes or more is drawn as a line in the performance curves
MIN_CURVE_POINTS = 3
# Result files of grid configs (made for heatmaps), whose results are not joined in curves
GRID_SOURCE = re.compile(r'grid')
# Up to this many curves in a chart get a legend entry each (else one per problem class)
MAX_LAYOUT_LEGEND = 10
# Line style and filled marker of the 1st, 2nd, ... layout of a problem class in a curve chart
LAYOUT_STYLES = (('-', True), ('-.', False), ((0, (4, 1, 1, 1, 1, 1)), True), (':', False))
# How the layouts in the legend of a curve chart read, per operation
LAYOUT_NOTES = {
    perf_model.CONTRACTION: ('Layout D[..] = A[..]·B[..]: index of each mode, first one stride-1; '
                             'indices of D and A are M, of D and B are N, of A and B are summed '
                             '(K).'),
    perf_model.PERMUTE: 'Layout: the input modes in output order (first mode stride-1).',
    perf_model.BINARY: 'Layout: the input modes in output order (first mode stride-1).',
    perf_model.TRINARY: 'Layout: the input modes in output order (first mode stride-1).',
    perf_model.REDUCTION: 'Layout: input rank, the modes kept in the output and the operator.',
}
# A heatmap needs this many cells
MIN_HEATMAP_CELLS = 4
# Results listed in worst_<op>.csv
WORST_COUNT = 20

OPERATION_TITLES = {
    perf_model.CONTRACTION: 'Contraction', perf_model.PERMUTE: 'Permute',
    perf_model.BINARY: 'Elementwise binary', perf_model.TRINARY: 'Elementwise trinary',
    perf_model.REDUCTION: 'Reduction',
}


def class_style(operation, problem_class):
    """(color, marker) of a problem class: fixed per class, muted for an unknown one."""
    classes = CLASSES.get(operation, ())
    if problem_class in classes:
        i = classes.index(problem_class)
        return SERIES_COLORS[i], SERIES_MARKERS[i]
    return MUTED, 'x'


def new_axes(width=9.0, height=5.5):
    figure, axes = plt.subplots(figsize=(width, height))
    figure.patch.set_facecolor(SURFACE)
    axes.set_facecolor(SURFACE)
    axes.grid(True, which='major', color=GRID, linewidth=0.8)
    axes.grid(True, which='minor', color=GRID, linewidth=0.4, alpha=0.6)
    axes.set_axisbelow(True)
    for side in ('top', 'right'):
        axes.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axes.spines[side].set_color(MUTED)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    axes.xaxis.label.set_color(TEXT_SECONDARY)
    axes.yaxis.label.set_color(TEXT_SECONDARY)
    return figure, axes


def plain_log_ticks(axes):
    """
    Plain numbers (3, 30, 3000) rather than powers of ten on log axes, and evenly spaced
    values on a log axis that spans less than a decade, which has at most one power of ten.
    """
    formatter = ticker.FuncFormatter(
        lambda value, _: f'{value:,.0f}' if value >= 1e5 else f'{value:g}')
    for axis, scale in ((axes.xaxis, axes.get_xscale()), (axes.yaxis, axes.get_yscale())):
        if scale == 'log':
            low, high = sorted(axis.get_view_interval())
            if low > 0 and high / low < 10:
                axis.set_major_locator(ticker.MaxNLocator(nbins=6))
            axis.set_major_formatter(formatter)
            axis.set_minor_formatter(ticker.NullFormatter())


def reference_line(axes, value, text, horizontal=True, color=None):
    """A ceiling or threshold line, labeled at its end rather than in the legend."""
    color = color or CEILING
    if horizontal:
        axes.axhline(value, color=color, linewidth=1.2, zorder=2)
        axes.annotate(text, xy=(1.0, value), xycoords=('axes fraction', 'data'),
                      xytext=(-4, 3), textcoords='offset points', ha='right', va='bottom',
                      color=TEXT_SECONDARY, fontsize=8)
    else:
        axes.axvline(value, color=color, linewidth=1.0, zorder=2)
        # at the bottom, clear of the horizontal ceilings at the top
        axes.annotate(text, xy=(value, 0.0), xycoords=('data', 'axes fraction'),
                      xytext=(3, 4), textcoords='offset points', ha='left', va='bottom',
                      rotation=90, color=TEXT_SECONDARY, fontsize=8)


def finish(figure, axes, title, path, note=None, legend_x=1.01):
    """Title, legend (left edge at legend_x in axes fraction), note and file of a chart."""
    plain_log_ticks(axes)
    axes.set_title(title, color=TEXT, fontsize=12, loc='left')
    handles, labels = axes.get_legend_handles_labels()
    if handles:
        legend = axes.legend(loc='upper left', bbox_to_anchor=(legend_x, 1.0), frameon=False,
                             fontsize=9)
        for text in legend.get_texts():
            text.set_color(TEXT_SECONDARY)
    if note:
        # below the axis label, however many lines the note has (bbox_inches='tight' keeps it)
        figure.text(0.01, -0.01, note, color=TEXT_SECONDARY, fontsize=8, ha='left', va='top')
    figure.savefig(path, dpi=110, bbox_inches='tight', facecolor=SURFACE)
    plt.close(figure)


def write_table(path, columns, rows):
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


# ------------------------------------------------------------------------------------------
# Results


def index_string(modes):
    """
    C-A-B index string of contraction modes [[A], [B], [D]], with letters in the order the
    modes appear in D, A, then B (first mode stride-1): [[0 2] [1 2] [0 1]] -> 'ab-ac-bc'.
    """
    if len(modes) < 3:
        return ''
    letters = {}
    for mode in modes[2] + modes[0] + modes[1]:
        letters.setdefault(mode, chr(ord('a') + len(letters)) if len(letters) < 26 else '?')
    return '-'.join(''.join(letters[m] for m in tensor) for tensor in (modes[2], modes[0],
                                                                         modes[1]))


def layout_of(operation, row):
    """
    What stays the same when only the extents of a problem change: the index string of a
    contraction, the output order (and rank) of an elementwise operation, the kept modes,
    rank and operator of a reduction. Results with the same layout form a performance curve.
    """
    if operation == perf_model.CONTRACTION:
        return index_string(perf_model.parse_int_lists(row.get('Modes')))
    rank = len((perf_model.parse_int_lists(row.get('Lengths')) or [[]])[0])
    if operation == perf_model.REDUCTION:
        kept = ' '.join(str(int(v)) for v in perf_model.parse_float_list(row.get('ReOrder')))
        operator = (row.get('OperatorReduce') or '').replace('HIPTENSOR_OP_', '').lower()
        return f'rank {rank} keep [{kept}] {operator}'.strip()
    order = ' '.join(str(int(v)) for v in perf_model.parse_float_list(row.get('PermutedOrder')))
    return f'[{order}]'


def aspect_of(operation, row):
    """
    The shape of a problem without its size, as log2 ratios rounded to integers: of M and N
    to K for a contraction, of every extent to the first one otherwise. Results of one
    layout and aspect at several sizes form a performance curve.
    """
    if operation == perf_model.CONTRACTION:
        shape = perf_model.gemm_shape(row)
        if not shape or not all(shape):
            return None
        return tuple(round(math.log2(v / shape[2])) for v in shape[:2])
    lengths = (perf_model.parse_int_lists(row.get('Lengths')) or [[]])[0]
    if not lengths or not all(lengths):
        return None
    return tuple(round(math.log2(v / lengths[0])) for v in lengths[1:])


class Result:
    """A measured row of a result CSV with its metrics."""

    def __init__(self, operation, row, source, metrics):
        self.operation = operation
        self.row = row
        self.source = source
        self.metrics = metrics
        self.problem_class = row.get('ProblemClass') or 'other'
        self.elapsed_ms = perf_model.number(row, 'ElapsedMs')
        self.series = perf_model.series_key(row)
        self.layout = layout_of(operation, row)
        self.aspect = aspect_of(operation, row)
        self.size = perf_model.curve_size(operation, row)
        self.grid = perf_model.grid_axes(operation, row)
        # GFLOP/s of the GEMM of the same M, N and K, and the ratio to it (contractions with
        # a GEMM baseline)
        self.gemm_gflops = None
        self.gemm_ratio = None


def load_results(results_dir, machine, clock_scale=None, mclk_scale=None):
    """{operation: [Result]} of the measured rows of every CSV in a results directory."""
    by_operation = {}
    for path in hiptensor_bench.result_files(results_dir):
        operation, rows = perf_model.read_results(path)
        if operation is None:
            continue
        for row in rows:
            if not perf_model.is_measured(row):
                continue
            metrics = perf_model.result_metrics(operation, row, machine, clock_scale,
                                                mclk_scale)
            by_operation.setdefault(operation, []).append(Result(operation, row, path.name,
                                                                 metrics))
    return by_operation


def scatter_by_class(axes, operation, points):
    """points: [(x, y, problem_class, hollow)]; one legend entry per class, with its count."""
    classes = list(CLASSES.get(operation, ()))
    classes += sorted({p[2] for p in points} - set(classes))
    for problem_class in classes:
        members = [p for p in points if p[2] == problem_class]
        if not members:
            continue
        color, marker = class_style(operation, problem_class)
        filled = [p for p in members if not p[3]]
        hollow = [p for p in members if p[3]]
        label = f'{problem_class} ({len(members)})'
        # smaller classes on top, so a large class does not hide them
        zorder = 4 - len(members) / len(points)
        if filled:
            axes.scatter([p[0] for p in filled], [p[1] for p in filled], s=36, color=color,
                         marker=marker, edgecolors=SURFACE, linewidths=0.8, label=label,
                         zorder=zorder)
            label = None
        if hollow:
            axes.scatter([p[0] for p in hollow], [p[1] for p in hollow], s=36,
                         facecolors='none', edgecolors=color, marker=marker, linewidths=1.2,
                         label=label, zorder=zorder)


HOLLOW_NOTE = (f'Hollow: operands (copies included) smaller than '
               f'{perf_model.CACHE_RESIDENT_FACTOR} x the caches, so cache-resident.')


def median_or_none(values):
    values = [v for v in values if v]
    return statistics.median(values) if values else None


# ------------------------------------------------------------------------------------------
# report


def series_files_name(series):
    """A series key as a file name part."""
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', series)


def by_series(results):
    groups = {}
    for r in results:
        groups.setdefault(r.series, []).append(r)
    return sorted(groups.items())


def clock_scales(machine, members, args):
    """
    (compute, bandwidth) scales of the median clocks of members, or (None, None) when both
    are 1 (no clocks, or no reference clocks); a scale that is 1 is returned as 1.0.
    """
    if args.no_clock_scale:
        return None, None
    clock = args.clock_scale or median_or_none(
        [machine.scales(r.row)[0] for r in members if perf_model.row_clocks(r.row)[0]])
    mclk = args.mclk_scale or median_or_none(
        [machine.scales(r.row)[1] for r in members if perf_model.row_clocks(r.row)[1]])
    if (clock and abs(clock - 1) > 1e-3) or (mclk and abs(mclk - 1) > 1e-3):
        return clock or 1.0, mclk or 1.0
    return None, None


def series_peak(machine, operation, members):
    """The published compute peak of a series: matrix for contractions, vector otherwise."""
    key = members[0].metrics['peak_key']
    if key not in perf_model.PEAK_KEYS:
        return None
    return machine.peak(key, vector=operation != perf_model.CONTRACTION)


def plot_roofline(operation, results, machine, out_dir, args):
    """One roofline per data and compute type of an operation."""
    written = []
    table = []
    for series, members in by_series(results):
        members = [r for r in members if r.metrics['intensity'] and r.metrics['gflops'] > 0]
        if not members:
            continue
        points = [(r.metrics['intensity'], r.metrics['gflops'], r.problem_class,
                   bool(r.metrics['cache_resident'])) for r in members]
        figure, axes = new_axes()
        axes.set_xscale('log')
        axes.set_yscale('log')
        scatter_by_class(axes, operation, points)
        x_low = min(p[0] for p in points) / 2
        x_high = max(p[0] for p in points) * 2
        bandwidth = machine.gbps and machine.gbps / machine.partitions
        peak = series_peak(machine, operation, members)
        draw_roof(axes, bandwidth, peak, x_low, x_high, 'published ceiling', scaled=False)
        clock, mclk = clock_scales(machine, members, args)
        if clock:
            draw_roof(axes, bandwidth and bandwidth * mclk, peak and peak * clock, x_low, x_high,
                      'ceiling at the median clocks of the run', scaled=True)
        axes.set_xlabel('Arithmetic intensity (FLOP/byte)')
        axes.set_ylabel('GFLOP/s')
        path = out_dir / f'roofline_{operation}_{series_files_name(series)}.png'
        note = HOLLOW_NOTE if any(p[3] for p in points) else None
        if operation != perf_model.CONTRACTION and not peak:
            note = ((note + ' ') if note else '') + \
                'No compute roof: the machine description has no vector_peak_gflops.'
        finish(figure, axes, f'{OPERATION_TITLES[operation]} roofline, {series} '
                             f'({len(points)} results)', path, note)
        written.append(path)
        table += [result_table_row(r) for r in members]
    if table:
        write_table(out_dir / f'roofline_{operation}.csv', RESULT_TABLE_COLUMNS, table)
    return written


def draw_roof(axes, bandwidth, peak, x_low, x_high, label, scaled):
    """The roofline min(peak, x * bandwidth) between x_low and x_high, where known."""
    if not bandwidth and not peak:
        return
    # the clock-scaled ceiling is the thinner, muted line
    style = dict(color=MUTED if scaled else CEILING, linewidth=0.9 if scaled else 1.4,
                 zorder=2, label=label)
    if bandwidth and peak:
        ridge = peak / bandwidth
        xs = [x_low, max(x_low, min(ridge, x_high)), x_high]
        axes.plot(xs, [min(peak, x * bandwidth) for x in xs], **style)
    elif bandwidth:
        axes.plot([x_low, x_high], [x_low * bandwidth, x_high * bandwidth], **style)
    else:
        axes.plot([x_low, x_high], [peak, peak], **style)


RESULT_TABLE_COLUMNS = ('Source', 'Operation', 'Series', 'ProblemClass', 'Layout', 'Lengths',
                        'Modes', 'TypeA', 'TypeCompute', 'Size', 'GFLOP/s', 'GB/s', 'Intensity',
                        'Ceiling', 'PercentOfCeiling', 'GemmGFLOP/s', 'GemmRatio', 'KernelName',
                        'FootprintBytes', 'OperandCopies', 'CacheResident', 'lowest-avg-freq',
                        'avg-MCLK')


def result_table_row(r):
    m = r.metrics
    sclk, mclk = perf_model.row_clocks(r.row)
    return (r.source, r.operation, r.series, r.problem_class, r.layout, r.row.get('Lengths', ''),
            r.row.get('Modes', r.row.get('PermutedOrder', r.row.get('ReOrder', ''))),
            r.row.get('TypeA', r.row.get('TypeIn', '')), r.row.get('TypeCompute', ''),
            '' if r.size is None else f'{r.size:.6g}',
            f'{m["gflops"]:.6g}', f'{m["gbps"]:.6g}',
            '' if m['intensity'] is None else f'{m["intensity"]:.6g}',
            '' if m['ceiling'] is None else f'{m["ceiling"]:.6g}',
            '' if m['efficiency'] is None else f'{100 * m["efficiency"]:.4g}',
            '' if r.gemm_gflops is None else f'{r.gemm_gflops:.6g}',
            '' if r.gemm_ratio is None else f'{r.gemm_ratio:.4g}',
            r.row.get('KernelName', ''),
            '' if m['footprint'] is None else int(m['footprint']), m['copies'],
            '' if m['cache_resident'] is None else int(m['cache_resident']),
            sclk or '', mclk or '')


# ------------------------------------------------------------------------------------------
# Performance curves


def size_axis(operation):
    """(label, scale from curve_size to the axis unit, log base) of the x axis of a curve."""
    if operation == perf_model.CONTRACTION:
        return 'Equivalent GEMM size (M N K)^(1/3)', 1.0, 2
    return 'Bytes moved by one call (MiB)', 1.0 / 2**20, 10


ELEMENT_BYTES = {'f16': 2, 'bf16': 2, 'f32': 4, 'f64': 8, 'cf32': 8, 'cf64': 16}


def square_gemm_ceiling(series, size, bandwidth, peak):
    """
    Roofline of a square GEMM of a size (M = N = K, A, B, C and D read or written once) in
    GFLOP/s, for the data type of a series; None when unknown.
    """
    data = series.split('-compute-')[0]
    element = ELEMENT_BYTES.get(data)
    if not element or not (bandwidth or peak):
        return None
    flops = (8 if data.startswith('c') else 2) * size**3
    intensity = flops / (4 * size**2 * element)
    terms = [t for t in (peak, bandwidth and intensity * bandwidth) if t]
    return min(terms)


def describe_layout(operation, layout):
    """
    A layout as a legend reads it: 'D[ab] = A[ac]·B[bc]' for a contraction index string
    'ab-ac-bc', 'output order [0 2 1]' for an elementwise operation, as is for a reduction.
    """
    if operation == perf_model.CONTRACTION:
        parts = layout.split('-')
        if len(parts) == 3:
            return f'D[{parts[0]}] = A[{parts[1]}]·B[{parts[2]}]'
        return layout
    if operation == perf_model.REDUCTION:
        return layout
    return f'output order {layout}'


def gemm_size(row):
    """Equivalent size (M N K)^(1/3) of a GEMM baseline row, or None."""
    shape = [perf_model.number(row, c) for c in ('M', 'N', 'K')]
    return math.prod(shape) ** (1.0 / 3.0) if all(shape) else None


def plot_perf(operation, results, machine, gemm_rows, out_dir, args):
    """
    Performance against the problem size, one chart per data and compute type: a line per
    layout with at least MIN_CURVE_POINTS sizes (colored by problem class), the other results
    as points, the ceiling, and for contractions the GEMMs of the same M, N and K.
    """
    contraction = operation == perf_model.CONTRACTION
    label, unit, base = size_axis(operation)
    value_of = (lambda r: r.metrics['gflops']) if contraction else (lambda r: r.metrics['gbps'])
    written = []
    table = []
    for series, members in by_series(results):
        members = [r for r in members if r.size and value_of(r) > 0]
        if not members:
            continue
        figure, axes = new_axes(width=10.0, height=6.0)
        axes.set_xscale('log', base=base)
        axes.set_yscale('log')
        # a curve: one layout and aspect of one result file at several sizes; the results of
        # grid configs (heatmaps) are not joined
        lines = {}
        for r in members:
            if r.aspect is not None and not GRID_SOURCE.search(r.source):
                lines.setdefault((r.source, r.problem_class, r.layout, r.aspect), []).append(r)
        curves = {key: sorted(group, key=lambda r: r.size) for key, group in lines.items()
                  if len({r.size for r in group}) >= MIN_CURVE_POINTS}
        in_curves = {id(r) for group in curves.values() for r in group}
        loose = [r for r in members if id(r) not in in_curves]
        labelled = set()
        # one legend entry per curve (class and layout) when they fit, else one per class
        per_layout = len(curves) <= MAX_LAYOUT_LEGEND
        order = CLASSES.get(operation, ())
        variant = {}
        for key in sorted(curves, key=lambda k: (order.index(k[1]) if k[1] in order
                                                 else len(order), k[1], k[2], k[0])):
            source, problem_class, layout, _ = key
            group = curves[key]
            color, marker = class_style(operation, problem_class)
            # layouts of one class share its color and differ in line style and marker fill
            k = variant[problem_class] = variant.get(problem_class, -1) + 1
            style = LAYOUT_STYLES[k % len(LAYOUT_STYLES)]
            xs = [r.size * unit for r in group]
            ys = [value_of(r) for r in group]
            if per_layout:
                legend = f'{problem_class}: {describe_layout(operation, layout)}'
            else:
                legend = problem_class if problem_class not in labelled else None
            labelled.add(problem_class)
            axes.plot(xs, ys, color=color, linewidth=1.6, linestyle=style[0], marker=marker,
                      markersize=5, markerfacecolor=color if style[1] else SURFACE,
                      markeredgecolor=color if not style[1] else SURFACE,
                      markeredgewidth=0.6 if style[1] else 1.1, label=legend, zorder=4)
        if loose:
            points = [(r.size * unit, value_of(r), r.problem_class,
                       bool(r.metrics['cache_resident'])) for r in loose]
            for problem_class in {p[2] for p in points}:
                color, marker = class_style(operation, problem_class)
                chosen = [p for p in points if p[2] == problem_class]
                legend = f'{problem_class}: other problems' if per_layout else (
                    None if problem_class in labelled else problem_class)
                labelled.add(problem_class)
                axes.scatter([p[0] for p in chosen], [p[1] for p in chosen], s=22, alpha=0.55,
                             color=color, marker=marker, edgecolors='none', label=legend,
                             zorder=3)

        x_values = [r.size * unit for r in members]
        x_low, x_high = min(x_values), max(x_values)
        bandwidth = machine.gbps and machine.gbps / machine.partitions
        peak = series_peak(machine, operation, members)
        clock, mclk = clock_scales(machine, members, args)
        if contraction:
            steps = [x_low * (x_high / x_low) ** (i / 40) for i in range(41)] \
                if x_high > x_low else [x_low]
            for scaled, (b, p) in ((False, (bandwidth, peak)),
                                   (True, (bandwidth and mclk and bandwidth * mclk,
                                           peak and clock and peak * clock))):
                if scaled and not clock:
                    continue
                if scaled and abs(clock - 1) <= 1e-3 and abs(mclk - 1) <= 1e-3:
                    continue
                ys = [square_gemm_ceiling(series, s, b, p) for s in steps]
                if all(ys):
                    axes.plot(steps, ys, color=MUTED if scaled else CEILING,
                              linewidth=0.9 if scaled else 1.3, linestyle='--', zorder=2,
                              label='ceiling of a square GEMM' + (
                                  ' at the median clocks' if scaled else ''))
            gemm = sorted(((gemm_size(g), g) for g in gemm_rows.get(series, [])
                           if gemm_size(g)), key=lambda p: p[0])
            if gemm:
                # a line through the square GEMMs (M = N = K), the other shapes as markers
                square = [(s, g) for s, g in gemm if g.get('M') == g.get('N') == g.get('K')]
                other = [(s, g) for s, g in gemm if (s, g) not in square]
                if square:
                    axes.plot([s for s, _ in square],
                              [perf_model.number(g, 'GFlops') for _, g in square], color=TEXT,
                              linewidth=1.0, linestyle=':', marker='x', markersize=4, zorder=3,
                              label='GEMM, M = N = K')
                if other:
                    axes.scatter([s for s, _ in other],
                                 [perf_model.number(g, 'GFlops') for _, g in other], s=14,
                                 marker='x', color=MUTED, linewidths=0.8, zorder=3,
                                 label='GEMM of the same M, N, K (other shapes)')
                table += [('gemm', series, '', '', f'{s:.6g}', g.get('GFlops', ''), '',
                           g.get('Tool', ''), f"{g.get('M')}x{g.get('N')}x{g.get('K')}")
                          for s, g in gemm]
        else:
            if bandwidth:
                reference_line(axes, bandwidth, f'memory bandwidth {bandwidth:g} GB/s')
            if bandwidth and mclk and abs(mclk - 1) > 1e-3:
                reference_line(axes, bandwidth * mclk, 'at the median memory clock',
                               color=MUTED)
            cache_mb = machine.cache_mb()
            if cache_mb:
                reference_line(axes, cache_mb, f'caches {cache_mb:g} MiB', horizontal=False,
                               color=MUTED)
        axes.set_xlabel(label)
        axes.set_ylabel('GFLOP/s' if contraction else 'GB/s (bytes moved / time)')
        path = out_dir / f'perf_{operation}_{series_files_name(series)}.png'
        note = (f'Lines: a layout measured at {MIN_CURVE_POINTS} or more sizes (bench-sweep '
                f'suites); faint points: the other problems.\n' + LAYOUT_NOTES[operation])
        finish(figure, axes, f'{OPERATION_TITLES[operation]} performance against problem '
                             f'size, {series}', path, note)
        written.append(path)
        table += [(r.source, series, r.problem_class, r.layout, f'{r.size * unit:.6g}',
                   f'{value_of(r):.6g}',
                   '' if r.metrics['efficiency'] is None else
                   f'{100 * r.metrics["efficiency"]:.4g}', r.row.get('KernelName', ''),
                   r.row.get('Lengths', '')) for r in members]
    if table:
        write_table(out_dir / f'perf_{operation}.csv',
                    ('Source', 'Series', 'ProblemClass', 'Layout', 'Size',
                     'GFLOP/s' if contraction else 'GB/s', 'PercentOfCeiling',
                     'KernelName or GemmTool', 'Lengths or MxNxK'), table)
    return written


# ------------------------------------------------------------------------------------------
# Heatmaps

# Sequential ramp (one hue, light to dark) for the fraction of the ceiling, and a diverging
# red - gray - blue scale for the ratio to GEMM (blue: faster than the GEMM)
SEQUENTIAL = ('#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b')
DIVERGING = ('#a52c2c', '#e34948', '#f0a3a2', '#f0efec', '#9ec5f4', '#3987e5', '#184f95')


def is_grid(cells):
    """True when cells cover a grid rather than a line: two columns with two rows each."""
    rows = {}
    for x, y in cells:
        rows.setdefault(x, set()).add(y)
    return sum(1 for ys in rows.values() if len(ys) >= 2) >= 2


def grid_cells(members, value):
    """{(log2 x, log2 y): [values]} of the results with grid axes and a value."""
    cells = {}
    for r in members:
        v = value(r)
        if r.grid and v:
            key = tuple(int(round(math.log2(axis))) for axis in r.grid)
            cells.setdefault(key, []).append(v)
    return cells


def draw_heatmap(cells, title, colorbar_label, colors, norm, fmt, path, axis_labels, note):
    xs = sorted({k[0] for k in cells})
    ys = sorted({k[1] for k in cells})
    grid = [[statistics.median(cells[(x, y)]) if (x, y) in cells else float('nan')
             for x in xs] for y in ys]
    figure, axes = new_axes(width=max(6.0, 0.75 * len(xs) + 3), height=max(4.0, 0.5 * len(ys)
                                                                            + 2))
    axes.grid(False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('ramp', colors)
    cmap = cmap.with_extremes(bad=SURFACE)
    image = axes.imshow(grid, origin='lower', aspect='auto', cmap=cmap, norm=norm)
    for j, row in enumerate(grid):
        for i, v in enumerate(row):
            if v == v:  # not NaN
                level = norm(v)
                # light text on the dark ends of the scale
                dark = (level < 0.2 or level > 0.75) if colors is DIVERGING else level > 0.5
                axes.text(i, j, fmt(v), ha='center', va='center', fontsize=7,
                          color=SURFACE if dark else TEXT)
    axes.set_xticks(range(len(xs)))
    axes.set_xticklabels([f'{2**x:g}' for x in xs], rotation=45)
    axes.set_yticks(range(len(ys)))
    axes.set_yticklabels([f'{2**y:g}' for y in ys])
    axes.set_xlabel(axis_labels[0])
    axes.set_ylabel(axis_labels[1])
    bar = figure.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
    bar.set_label(colorbar_label, color=TEXT_SECONDARY, fontsize=9)
    bar.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    bar.outline.set_visible(False)
    axes.set_title(title, color=TEXT, fontsize=12, loc='left')
    if note:
        # below the rotated tick labels and the axis label
        figure.text(0.01, -0.06, note, color=TEXT_SECONDARY, fontsize=8, ha='left', va='top')
    figure.savefig(path, dpi=110, bbox_inches='tight', facecolor=SURFACE)
    plt.close(figure)


GRID_LABELS = {
    perf_model.CONTRACTION: ('sqrt(M N)', 'K'),
    perf_model.REDUCTION: ('Kept extent', 'Reduced extent'),
}


def plot_heatmaps(operation, results, out_dir):
    """
    Heatmaps of the results with two grid axes (perf_model.grid_axes), one per data type and
    problem class with at least MIN_HEATMAP_CELLS cells: the percentage of the ceiling, and
    for contractions the ratio to the GEMM of the same M, N and K.
    """
    written = []
    table = []
    labels = GRID_LABELS.get(operation, ('Extent of mode 0 (stride 1)', 'Extent of mode 1'))
    note = 'Cells: log2 bins of the axes; the median of the results in a cell.'
    for series, members in by_series(results):
        classes = sorted({r.problem_class for r in members})
        for problem_class in classes:
            group = [r for r in members if r.problem_class == problem_class and r.grid]
            stem = f'heatmap_{operation}_{series_files_name(series)}_{problem_class}'
            name = f'{OPERATION_TITLES[operation]} {problem_class}, {series}'
            cells = grid_cells(group, lambda r: r.metrics['efficiency'] and
                               100 * r.metrics['efficiency'])
            if len(cells) >= MIN_HEATMAP_CELLS and is_grid(cells):
                path = out_dir / f'{stem}_ceiling.png'
                draw_heatmap(cells, f'{name}: % of the ceiling', '% of the ceiling',
                             SEQUENTIAL, matplotlib.colors.Normalize(0, 100),
                             lambda v: f'{v:.2g}', path,
                             labels, note)
                written.append(path)
                table += [(series, problem_class, 'PercentOfCeiling', 2**k[0], 2**k[1],
                           f'{statistics.median(v):.4g}', len(v)) for k, v in sorted(cells.items())]
            cells = grid_cells(group, lambda r: r.gemm_ratio)
            if len(cells) >= MIN_HEATMAP_CELLS and is_grid(cells):
                path = out_dir / f'{stem}_gemm.png'
                values = [v for vs in cells.values() for v in vs]
                spread = max(2.0, max(max(values), 1 / min(values)))
                draw_heatmap(cells, f'{name}: GFLOP/s over the GEMM of the same M, N, K',
                             'contraction / GEMM (log scale)', DIVERGING,
                             matplotlib.colors.LogNorm(1 / spread, spread),
                             lambda v: f'{v:.2f}', path, labels, note)
                written.append(path)
                table += [(series, problem_class, 'GemmRatio', 2**k[0], 2**k[1],
                           f'{statistics.median(v):.4g}', len(v)) for k, v in sorted(cells.items())]
    if table:
        write_table(out_dir / f'heatmap_{operation}.csv',
                    ('Series', 'ProblemClass', 'Value', labels[0], labels[1], 'Median',
                     'Results'), table)
    return written


# ------------------------------------------------------------------------------------------
# Efficiency distribution and the worst results


def plot_efficiency(operation, results, out_dir):
    """
    The percentage of the ceiling of every result, one row per data type and problem class
    with its median, and worst_<operation>.csv: the WORST_COUNT results furthest from their
    ceiling, the ones to look at first.
    """
    members = [r for r in results if r.metrics['efficiency']]
    if not members:
        return []
    order = CLASSES.get(operation, ())
    rows = sorted({(r.series, r.problem_class) for r in members},
                  key=lambda c: (c[0], order.index(c[1]) if c[1] in order else len(order), c[1]))
    rows.reverse()  # the first row at the top
    figure, axes = new_axes(width=10.0, height=max(3.0, 0.38 * len(rows) + 1.5))
    axes.set_xscale('log')
    worst = sorted(members, key=lambda r: r.metrics['efficiency'])[:WORST_COUNT]
    worst_ids = {id(r) for r in worst}
    # legend entries first, in the class order, rather than in the (reversed) row order
    labelled = set()
    for problem_class in sorted({c for _, c in rows},
                                key=lambda c: (order.index(c) if c in order else len(order), c)):
        color, marker = class_style(operation, problem_class)
        axes.scatter([], [], s=22, marker=marker, color=color, label=problem_class)
        labelled.add(problem_class)
    for index, (series, problem_class) in enumerate(rows):
        group = [r for r in members if (r.series, r.problem_class) == (series, problem_class)]
        color, marker = class_style(operation, problem_class)
        offsets = [((i % 5) - 2) * 0.07 for i in range(len(group))]
        for hollow in (False, True):
            chosen = [(100 * r.metrics['efficiency'], index + o) for o, r in zip(offsets, group)
                      if bool(r.metrics['cache_resident']) == hollow]
            if not chosen:
                continue
            legend = problem_class if problem_class not in labelled else None
            labelled.add(problem_class)
            axes.scatter([c[0] for c in chosen], [c[1] for c in chosen], s=22, marker=marker,
                         facecolors='none' if hollow else color, edgecolors=color,
                         linewidths=1.0 if hollow else 0.4, zorder=3, label=legend)
        circled = [(100 * r.metrics['efficiency'], index + o) for o, r in zip(offsets, group)
                   if id(r) in worst_ids]
        if circled:
            axes.scatter([c[0] for c in circled], [c[1] for c in circled], s=70,
                         facecolors='none', edgecolors=TEXT, linewidths=0.8, zorder=4)
        median = statistics.median(100 * r.metrics['efficiency'] for r in group)
        axes.plot([median, median], [index - 0.3, index + 0.3], color=TEXT, linewidth=1.6,
                  zorder=5)
        # the median's value just above the end of its tick, clear of the jittered points
        axes.annotate(f'{median:.3g}%', xy=(median, index + 0.3), xytext=(0, 1),
                      textcoords='offset points', ha='center', va='bottom', fontsize=7,
                      color=TEXT, zorder=6)
    reference_line(axes, 100, 'ceiling', horizontal=False)
    axes.set_yticks(range(len(rows)))
    counts = collections.Counter((r.series, r.problem_class) for r in members)
    axes.set_yticklabels([f'{s}  {c} ({counts[(s, c)]})' for s, c in rows], fontsize=8)
    axes.set_ylim(-0.6, len(rows) - 0.4)
    unit = 'compute or bandwidth ceiling' if operation == perf_model.CONTRACTION else \
        'bandwidth ceiling'
    axes.set_xlabel(f'% of the {unit}')
    path = out_dir / f'efficiency_{operation}.png'
    note = (f'Ticks: median per row, with its value. Circled: the {len(worst)} results '
            f'furthest from their ceiling, listed in worst_{operation}.csv.')
    if any(r.metrics['cache_resident'] for r in members):
        note += ' ' + HOLLOW_NOTE
    finish(figure, axes, f'{OPERATION_TITLES[operation]}: % of the ceiling by type and class',
           path, note)
    write_table(out_dir / f'efficiency_{operation}.csv', RESULT_TABLE_COLUMNS,
                [result_table_row(r) for r in members])
    write_table(out_dir / f'worst_{operation}.csv', RESULT_TABLE_COLUMNS,
                [result_table_row(r) for r in worst])
    return [path]


def summary_rows(operation, results):
    """Per data type and problem class: count, median and lowest % of the ceiling, and the
    geometric mean of the ratio to GEMM."""
    rows = []
    for series, members in by_series(results):
        for problem_class in sorted({r.problem_class for r in members}):
            group = [r for r in members if r.problem_class == problem_class]
            efficiency = [100 * r.metrics['efficiency'] for r in group if r.metrics['efficiency']]
            ratio = perf_model.geometric_mean([r.gemm_ratio for r in group])
            rows.append((operation, series, problem_class, len(group),
                         f'{statistics.median(efficiency):.4g}' if efficiency else '',
                         f'{min(efficiency):.4g}' if efficiency else '',
                         '' if ratio is None else f'{ratio:.4g}'))
    return rows


def gemm_baseline_by_series(results_dir):
    """{series: [GEMM baseline row]} and {gemm key: GFLOP/s} of gemm_baseline.csv."""
    baseline = hiptensor_bench.read_gemm_baseline(results_dir)
    rows = {}
    for row in baseline.values():
        rows.setdefault(perf_model.series_key(row), []).append(row)
    gflops = {key: perf_model.number(row, 'GFlops') for key, row in baseline.items()}
    return rows, gflops


def command_report(args):
    results_dir = Path(args.results_dir)
    manifest = hiptensor_bench.read_manifest(results_dir)
    machine = machine_from_args(args, manifest.get('arch'))
    clock_scale = None if not args.no_clock_scale else 1.0
    mclk_scale = None if not args.no_clock_scale else 1.0
    if args.clock_scale is not None:
        clock_scale = args.clock_scale
    if args.mclk_scale is not None:
        mclk_scale = args.mclk_scale
    by_operation = load_results(results_dir, machine, clock_scale, mclk_scale)
    if not by_operation:
        raise SystemExit(f'no measured result in {results_dir}')
    out_dir = Path(args.output_dir or results_dir / 'plots')
    out_dir.mkdir(parents=True, exist_ok=True)
    gemm_rows, gemm_gflops = gemm_baseline_by_series(results_dir)
    for r in by_operation.get(perf_model.CONTRACTION, []):
        key = hiptensor_bench.gemm_key(r.row)
        g = gemm_gflops.get(key) if key else None
        if g and r.metrics['gflops'] > 0:
            r.gemm_gflops = g
            r.gemm_ratio = r.metrics['gflops'] / g

    written = []
    summary = []
    for operation in perf_model.OPERATIONS:
        results = by_operation.get(operation)
        if not results:
            continue
        written += plot_roofline(operation, results, machine, out_dir, args)
        written += plot_perf(operation, results, machine,
                             gemm_rows if operation == perf_model.CONTRACTION else {},
                             out_dir, args)
        written += plot_heatmaps(operation, results, out_dir)
        written += plot_efficiency(operation, results, out_dir)
        summary += summary_rows(operation, results)
    write_table(out_dir / 'summary.csv',
                ('Operation', 'Series', 'ProblemClass', 'Results', 'MedianPercentOfCeiling',
                 'LowestPercentOfCeiling', 'GeomeanGemmRatio'), summary)
    if machine.gbps is None and not machine.peak_gflops:
        print('no machine description (--machine-file, --gbps, --peak-gflops): the charts '
              'show no ceilings and no fraction of them', file=sys.stderr)
    if not gemm_gflops and by_operation.get(perf_model.CONTRACTION):
        print('no gemm_baseline.csv: no GEMM curves or GEMM heatmaps (hiptensor_bench.py gemm)',
              file=sys.stderr)
    for path in written:
        print(path)
    return 0

# ------------------------------------------------------------------------------------------
# compare


def command_compare(args):
    dir_a, dir_b = Path(args.results_a), Path(args.results_b)
    label_a = args.label_a or dir_a.name
    label_b = args.label_b or dir_b.name
    no_machine = perf_model.Machine()
    results_a = load_results(dir_a, no_machine)
    results_b = load_results(dir_b, no_machine)
    out_dir = Path(args.output_dir or dir_a / f'compare_{dir_b.name}')
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for operation in perf_model.OPERATIONS:
        index_b = {}
        for r in results_b.get(operation, []):
            index_b.setdefault(perf_model.problem_key(r.row), r)
        duplicates = len(results_b.get(operation, [])) - len(index_b)
        if duplicates:
            print(f'{operation}: {duplicates} results of {label_b} repeat a problem; the first '
                  f'one is compared', file=sys.stderr)
        pairs = []
        for a in results_a.get(operation, []):
            b = index_b.get(perf_model.problem_key(a.row))
            if b is None or not a.elapsed_ms or not b.elapsed_ms:
                continue
            time_a, time_b = a.elapsed_ms, b.elapsed_ms
            if args.per_clock:
                clock_a, clock_b = perf_model.row_clocks(a.row)[0], perf_model.row_clocks(b.row)[0]
                if not clock_a or not clock_b:
                    continue
                time_a, time_b = time_a * clock_a, time_b * clock_b
            pairs.append((time_b / time_a, a, b))
        if not pairs:
            continue
        pairs.sort(key=lambda p: p[0], reverse=True)
        figure, axes = new_axes(width=max(9.0, min(18.0, 0.04 * len(pairs) + 6)))
        axes.set_yscale('log')
        points = [(i, speedup, a.problem_class, False) for i, (speedup, a, _) in enumerate(pairs)]
        scatter_by_class(axes, operation, points)
        reference_line(axes, 1.0, 'equal')
        axes.set_xticks([])
        axes.set_xlabel(f'{len(pairs)} problems in both, sorted')
        per = ' per clock' if args.per_clock else ''
        axes.set_ylabel(f'Speedup of {label_a} over {label_b}{per} (time {label_b} / time '
                        f'{label_a})')
        geomean = perf_model.geometric_mean([p[0] for p in pairs])
        path = out_dir / f'speedup_{operation}.png'
        finish(figure, axes, f'{OPERATION_TITLES[operation]}: {label_a} against {label_b}{per} '
                             f'(geometric mean {geomean:.3g})', path)
        write_table(out_dir / f'speedup_{operation}.csv',
                    ('ProblemClass', 'Problem', f'{label_a} ms', f'{label_b} ms', 'Speedup'),
                    [(a.problem_class, ' | '.join(f'{k}={v}' for k, v in
                                                   perf_model.problem_key(a.row)),
                      a.elapsed_ms, b.elapsed_ms, f'{speedup:.4g}')
                     for speedup, a, b in pairs])
        written.append(path)
        unmatched = len(results_a.get(operation, [])) - len(pairs)
        if unmatched:
            print(f'{operation}: {unmatched} results of {label_a} have no match in {label_b}',
                  file=sys.stderr)
    for path in written:
        print(path)
    if not written:
        raise SystemExit('no problem was measured in both result sets')
    return 0


# ------------------------------------------------------------------------------------------


def machine_from_args(args, arch=None):
    return perf_model.load_machine(
        machine_file=args.machine_file, arch=args.arch or arch, gbps=args.gbps,
        peak_gflops=perf_model.parse_peak_gflops(args.peak_gflops), l2_mb=args.l2_mb,
        mall_mb=args.mall_mb, sclk_peak_mhz=args.sclk_peak_mhz, mclk_max_mhz=args.mclk_max_mhz,
        partitions=args.partitions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    report = commands.add_parser('report', help='plot one result set')
    report.add_argument('results_dir')
    report.add_argument('--output-dir', help='default: RESULTS_DIR/plots')
    report.add_argument('--machine-file',
                        help='YAML with gbps, peak_gflops {f16, bf16, f32, f64}, sclk_peak_mhz, '
                             'mclk_max_mhz, l2_mb, mall_mb, partitions; options override it')
    report.add_argument('--arch', help='gfx name for the built-in bandwidth (default: from '
                                       'manifest.json)')
    report.add_argument('--gbps', type=float, help='memory bandwidth in GB/s')
    report.add_argument('--peak-gflops', dest='peak_gflops',
                        help='compute peaks in GFLOP/s, e.g. f16=1000000,f32=100000')
    report.add_argument('--l2-mb', dest='l2_mb', type=float, help='L2 size in MiB')
    report.add_argument('--mall-mb', dest='mall_mb', type=float,
                        help='memory-side last-level cache (MALL) size in MiB')
    report.add_argument('--sclk-peak-mhz', dest='sclk_peak_mhz', type=float,
                        help='engine clock the compute peaks are quoted at')
    report.add_argument('--mclk-max-mhz', dest='mclk_max_mhz', type=float,
                        help='memory clock the bandwidth is quoted at')
    report.add_argument('--partitions', type=int,
                        help='compute partitions the peaks and bandwidth are split across')
    report.add_argument('--clock-scale', dest='clock_scale', type=float,
                        help='scale of every compute peak, instead of the sampled clocks')
    report.add_argument('--mclk-scale', dest='mclk_scale', type=float,
                        help='scale of the bandwidth, instead of the sampled memory clock')
    report.add_argument('--no-clock-scale', dest='no_clock_scale', action='store_true',
                        help='ignore the sampled clocks: compare with the published ceilings')

    compare = commands.add_parser('compare', help='speedups of one result set over another')
    compare.add_argument('results_a')
    compare.add_argument('results_b')
    compare.add_argument('--label-a', dest='label_a')
    compare.add_argument('--label-b', dest='label_b')
    compare.add_argument('--output-dir', help='default: RESULTS_A/compare_<B>')
    compare.add_argument('--per-clock', dest='per_clock', action='store_true',
                         help='multiply each time by its sampled engine clock (cycles rather '
                              'than time), to compare GPUs or runs at different clocks')

    args = parser.parse_args(argv)
    if args.command == 'report':
        return command_report(args)
    return command_compare(args)


if __name__ == '__main__':
    sys.exit(main())
