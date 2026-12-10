#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Plots the results of hiptensor_bench.py (or of any CSVs the hipTensor benchmark clients or
tensor-benchmark write).

  hiptensor_plot.py report RESULTS_DIR [machine options]
      Writes to RESULTS_DIR/plots, each chart with a CSV of the values it shows:
        roofline_<compute>.png  contractions: GFLOP/s against arithmetic intensity, under
                                the compute peak and the bandwidth ceiling
        efficiency_<op>.png     every result's fraction of its ceiling, sorted
        gemm_ratio.png          contractions against the GEMM of the same M, N and K
                                (needs gemm_baseline.csv from hiptensor_bench.py gemm)
        bandwidth_<op>.png      elementwise and reduction bandwidth by problem class
        sweep_<op>.png          bandwidth or efficiency against the operand bytes of a call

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
import csv
import statistics
import sys
from pathlib import Path

try:
    import matplotlib
except ImportError:
    sys.exit('hiptensor_plot.py needs matplotlib (for example: python3 -m pip install matplotlib)')

matplotlib.use('Agg')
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
    formatter = ticker.FuncFormatter(lambda value, _: f'{value:g}')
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
        axes.annotate(text, xy=(value, 1.0), xycoords=('data', 'axes fraction'),
                      xytext=(3, -4), textcoords='offset points', ha='left', va='top',
                      rotation=90, color=TEXT_SECONDARY, fontsize=8)


def finish(figure, axes, title, path, note=None):
    plain_log_ticks(axes)
    axes.set_title(title, color=TEXT, fontsize=12, loc='left')
    handles, labels = axes.get_legend_handles_labels()
    if handles:
        legend = axes.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False,
                             fontsize=9)
        for text in legend.get_texts():
            text.set_color(TEXT_SECONDARY)
    if note:
        figure.text(0.01, 0.005, note, color=TEXT_SECONDARY, fontsize=8, ha='left', va='bottom')
    figure.savefig(path, dpi=110, bbox_inches='tight', facecolor=SURFACE)
    plt.close(figure)


def write_table(path, columns, rows):
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


# ------------------------------------------------------------------------------------------
# Results


class Result:
    """A measured row of a result CSV with its metrics."""

    def __init__(self, operation, row, source, metrics):
        self.operation = operation
        self.row = row
        self.source = source
        self.metrics = metrics
        self.problem_class = row.get('ProblemClass') or 'other'
        self.elapsed_ms = perf_model.number(row, 'ElapsedMs')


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


def plot_roofline(results, machine, out_dir, args):
    """One roofline per compute peak key of the contractions."""
    written = []
    table = []
    by_key = {}
    for result in results:
        by_key.setdefault(result.metrics['peak_key'] or 'unknown', []).append(result)
    for key, members in sorted(by_key.items()):
        points = [(r.metrics['intensity'], r.metrics['gflops'], r.problem_class,
                   bool(r.metrics['cache_resident']))
                  for r in members if r.metrics['intensity'] and r.metrics['gflops'] > 0]
        if not points:
            continue
        figure, axes = new_axes()
        axes.set_xscale('log')
        axes.set_yscale('log')
        scatter_by_class(axes, perf_model.CONTRACTION, points)

        x_low = min(p[0] for p in points) / 2
        x_high = max(p[0] for p in points) * 2
        draw_roof(axes, machine.gbps and machine.gbps / machine.partitions,
                  machine.peak(key) if key in perf_model.PEAK_KEYS else None,
                  x_low, x_high, "published ceiling", scaled=False)
        if not args.no_clock_scale:
            # the ceiling at the median clocks the results ran at
            # only the results that report clocks; explicit scales apply to all of them
            clock = args.clock_scale or median_or_none(
                [machine.scales(r.row)[0] for r in members if perf_model.row_clocks(r.row)[0]])
            mclk = args.mclk_scale or median_or_none(
                [machine.scales(r.row)[1] for r in members if perf_model.row_clocks(r.row)[1]])
            if (clock and abs(clock - 1) > 1e-3) or (mclk and abs(mclk - 1) > 1e-3):
                peak = machine.peak(key) if key in perf_model.PEAK_KEYS else None
                draw_roof(axes, machine.gbps and machine.gbps * (mclk or 1) / machine.partitions,
                          peak and peak * (clock or 1), x_low, x_high,
                          "ceiling at the median clocks of the run", scaled=True)
        axes.set_xlabel('Arithmetic intensity (FLOP/byte)')
        axes.set_ylabel('GFLOP/s')
        path = out_dir / f'roofline_{key}.png'
        finish(figure, axes, f'Contraction roofline, {key} compute ({len(points)} results)',
               path, HOLLOW_NOTE if any(p[3] for p in points) else None)
        written.append(path)
        table += [result_table_row(r) for r in members
                  if r.metrics['intensity'] and r.metrics['gflops'] > 0]
    if table:
        write_table(out_dir / 'roofline.csv', RESULT_TABLE_COLUMNS, table)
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


RESULT_TABLE_COLUMNS = ('Source', 'Operation', 'ProblemClass', 'Lengths', 'Modes', 'TypeA',
                        'TypeCompute', 'GFLOP/s', 'GB/s', 'Intensity', 'Ceiling',
                        'PercentOfCeiling', 'FootprintBytes', 'OperandCopies', 'CacheResident',
                        'lowest-avg-freq', 'avg-MCLK')


def result_table_row(r):
    m = r.metrics
    sclk, mclk = perf_model.row_clocks(r.row)
    return (r.source, r.operation, r.problem_class, r.row.get('Lengths', ''),
            r.row.get('Modes', r.row.get('PermutedOrder', r.row.get('ReOrder', ''))),
            r.row.get('TypeA', r.row.get('TypeIn', '')), r.row.get('TypeCompute', ''),
            f'{m["gflops"]:.6g}', f'{m["gbps"]:.6g}',
            '' if m['intensity'] is None else f'{m["intensity"]:.6g}',
            '' if m['ceiling'] is None else f'{m["ceiling"]:.6g}',
            '' if m['efficiency'] is None else f'{100 * m["efficiency"]:.4g}',
            '' if m['footprint'] is None else int(m['footprint']), m['copies'],
            '' if m['cache_resident'] is None else int(m['cache_resident']),
            sclk or '', mclk or '')


def plot_efficiency(operation, results, out_dir):
    """Every result's percentage of its ceiling, sorted, colored by class."""
    # a zero efficiency (a time too short to report any FLOPs) cannot be drawn on a log scale
    members = sorted((r for r in results if r.metrics['efficiency']),
                     key=lambda r: r.metrics['efficiency'], reverse=True)
    if not members:
        return []
    figure, axes = new_axes(width=max(9.0, min(18.0, 0.04 * len(members) + 6)))
    classes = list(CLASSES.get(operation, ()))
    classes += sorted({r.problem_class for r in members} - set(classes))
    for i, r in enumerate(members):
        color, _ = class_style(operation, r.problem_class)
        hollow = bool(r.metrics['cache_resident'])
        axes.bar(i, 100 * r.metrics['efficiency'], width=0.8,
                 color=SURFACE if hollow else color, edgecolor=color,
                 linewidth=0.8 if hollow else 0)
    # legend: one filled swatch per class, in class order
    for problem_class in classes:
        count = sum(1 for r in members if r.problem_class == problem_class)
        if count:
            axes.bar(0, 0, color=class_style(operation, problem_class)[0],
                     label=f'{problem_class} ({count})')
    reference_line(axes, 100, 'ceiling')
    if 100 * members[-1].metrics['efficiency'] < 2:
        axes.set_yscale('log')  # results far below the ceiling would not show on a linear scale
    axes.set_xlim(-1, len(members))
    axes.set_xticks([])
    axes.set_xlabel(f'{len(members)} results, sorted')
    unit = 'compute or bandwidth ceiling' if operation == perf_model.CONTRACTION else \
        'bandwidth ceiling'
    axes.set_ylabel(f'% of the {unit}')
    axes.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    plain_log_ticks(axes)
    path = out_dir / f'efficiency_{operation}.png'
    figure_title = f'{OPERATION_TITLES[operation]}: fraction of the ceiling'
    axes.set_title(figure_title, color=TEXT, fontsize=12, loc='left')
    note = HOLLOW_NOTE if any(r.metrics['cache_resident'] for r in members) else None
    if note:
        figure.text(0.01, 0.005, note, color=TEXT_SECONDARY, fontsize=8)
    figure.savefig(path, dpi=110, bbox_inches='tight', facecolor=SURFACE)
    plt.close(figure)
    write_table(out_dir / f'efficiency_{operation}.csv', RESULT_TABLE_COLUMNS,
                [result_table_row(r) for r in members])
    return [path]


def plot_gemm_ratio(results, results_dir, out_dir):
    """Contraction GFLOP/s over the GFLOP/s of the GEMM of the same M, N and K."""
    baseline = hiptensor_bench.read_gemm_baseline(results_dir)
    pairs = []
    for r in results:
        key = hiptensor_bench.gemm_key(r.row)
        gemm = baseline.get(key) if key else None
        gemm_gflops = perf_model.number(gemm or {}, 'GFlops')
        if gemm_gflops and r.metrics['gflops'] > 0:
            pairs.append((r.metrics['gflops'] / gemm_gflops, r, gemm))
    if not pairs:
        return []
    pairs.sort(key=lambda p: p[0], reverse=True)
    figure, axes = new_axes(width=max(9.0, min(18.0, 0.04 * len(pairs) + 6)))
    axes.set_yscale('log')
    points = [(i, ratio, r.problem_class, False) for i, (ratio, r, _) in enumerate(pairs)]
    scatter_by_class(axes, perf_model.CONTRACTION, points)
    reference_line(axes, 1.0, 'equal-size GEMM')
    axes.set_xticks([])
    axes.set_xlabel(f'{len(pairs)} contractions, sorted')
    axes.set_ylabel('Contraction GFLOP/s / GEMM GFLOP/s')
    geomean = perf_model.geometric_mean([p[0] for p in pairs])
    path = out_dir / 'gemm_ratio.png'
    finish(figure, axes, f'Contractions against the GEMM of the same M, N and K '
                         f'(geometric mean {geomean:.2f})', path)
    write_table(out_dir / 'gemm_ratio.csv',
                ('Source', 'ProblemClass', 'Lengths', 'Modes', 'TypeA', 'TypeCompute', 'M', 'N',
                 'K', 'GFLOP/s', 'GemmGFLOP/s', 'Ratio', 'GemmTool'),
                [(r.source, r.problem_class, r.row.get('Lengths'), r.row.get('Modes'),
                  r.row.get('TypeA'), r.row.get('TypeCompute'), g['M'], g['N'], g['K'],
                  f'{r.metrics["gflops"]:.6g}', g['GFlops'], f'{ratio:.4g}', g['Tool'])
                 for ratio, r, g in pairs])
    return [path]


def plot_bandwidth(operation, results, machine, out_dir):
    """Bandwidth of every result, one column of points per problem class."""
    classes = [c for c in CLASSES.get(operation, ()) if any(r.problem_class == c
                                                             for r in results)]
    classes += sorted({r.problem_class for r in results} - set(classes))
    if not classes:
        return []
    figure, axes = new_axes(width=max(7.0, 1.6 * len(classes) + 4))
    for column, problem_class in enumerate(classes):
        members = [r for r in results if r.problem_class == problem_class]
        color, marker = class_style(operation, problem_class)
        count = len(members)
        offsets = [((i % 9) - 4) * 0.06 for i in range(count)]
        for hollow in (False, True):
            chosen = [(column + o, r.metrics['gbps']) for o, r in zip(offsets, members)
                      if bool(r.metrics['cache_resident']) == hollow]
            if not chosen:
                continue
            axes.scatter([c[0] for c in chosen], [c[1] for c in chosen], s=28, marker=marker,
                         facecolors='none' if hollow else color, edgecolors=color,
                         linewidths=1.1 if hollow else 0.6, zorder=3)
        median = statistics.median(r.metrics['gbps'] for r in members)
        axes.plot([column - 0.3, column + 0.3], [median, median], color=TEXT, linewidth=1.6,
                  zorder=4)
    bandwidth = machine.bandwidth()
    if bandwidth:
        reference_line(axes, bandwidth, f'memory bandwidth {bandwidth:g} GB/s')
    axes.set_xticks(range(len(classes)))
    axes.set_xticklabels([f'{c}\n({sum(1 for r in results if r.problem_class == c)})'
                          for c in classes])
    axes.set_ylabel('GB/s (bytes moved / time)')
    axes.set_xlim(-0.6, len(classes) - 0.4)
    path = out_dir / f'bandwidth_{operation}.png'
    note = 'Bars: median of each class.'
    if any(r.metrics['cache_resident'] for r in results):
        note += ' ' + HOLLOW_NOTE
    finish(figure, axes, f'{OPERATION_TITLES[operation]} bandwidth by problem class', path, note)
    write_table(out_dir / f'bandwidth_{operation}.csv', RESULT_TABLE_COLUMNS,
                [result_table_row(r) for r in results])
    return [path]


def plot_sweep(operation, results, machine, out_dir):
    """
    Bandwidth (efficiency for contractions) against the operand bytes of one call. The copies
    of flushing are not on the x axis, so whether a point is hollow (cache-resident) does not
    follow from its side of the cache line.
    """
    contraction = operation == perf_model.CONTRACTION
    points = []
    plotted = []
    for r in results:
        footprint = r.metrics['footprint']
        value = (r.metrics['efficiency'] and 100 * r.metrics['efficiency']) if contraction \
            else r.metrics['gbps']
        if footprint and value:
            # x: the problem's own operands; the copies of flushing only decide residency
            points.append((footprint / 2**20, value, r.problem_class,
                           bool(r.metrics['cache_resident'])))
            plotted.append(r)
    if not points:
        return []
    figure, axes = new_axes()
    axes.set_xscale('log')
    scatter_by_class(axes, operation, points)
    cache_mb = machine.cache_mb()
    if cache_mb:
        reference_line(axes, cache_mb, f'caches {cache_mb:g} MiB', horizontal=False, color=MUTED)
    if not contraction and machine.bandwidth():
        reference_line(axes, machine.bandwidth(), 'memory bandwidth')
    elif contraction:
        reference_line(axes, 100, 'ceiling')
    axes.set_xlabel('Operand bytes of one call (MiB)')
    axes.set_ylabel('% of the ceiling' if contraction else 'GB/s')
    path = out_dir / f'sweep_{operation}.png'
    finish(figure, axes, f'{OPERATION_TITLES[operation]} against the operand footprint', path,
           HOLLOW_NOTE + ' x: one call, without the copies.' if any(p[3] for p in points)
           else None)
    write_table(out_dir / f'sweep_{operation}.csv', RESULT_TABLE_COLUMNS,
                [result_table_row(r) for r in plotted])
    return [path]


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

    written = []
    for operation in perf_model.OPERATIONS:
        results = by_operation.get(operation)
        if not results:
            continue
        if operation == perf_model.CONTRACTION:
            written += plot_roofline(results, machine, out_dir, args)
            written += plot_gemm_ratio(results, results_dir, out_dir)
        else:
            written += plot_bandwidth(operation, results, machine, out_dir)
        written += plot_efficiency(operation, results, out_dir)
        written += plot_sweep(operation, results, machine, out_dir)
    if machine.gbps is None and not machine.peak_gflops:
        print('no machine description (--machine-file, --gbps, --peak-gflops): the charts '
              'show no ceilings and no fraction of them', file=sys.stderr)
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
