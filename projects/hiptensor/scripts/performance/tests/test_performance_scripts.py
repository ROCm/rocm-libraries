# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""
Host-only tests of perf_model.py, hiptensor_bench.py and hiptensor_plot.py (no GPU).
Run from scripts/performance: python3 -m pytest tests
"""

import argparse
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hiptensor_bench  # noqa: E402
import hiptensor_plot  # noqa: E402
import perf_model  # noqa: E402

BENCH_COLUMNS = ('Backend, KernelName, PlanMs, MedianMs, MinMs, MaxMs, StdevMs, Iterations, '
                 'FootprintBytes, ProblemClass, OperandCopies')

CONTRACTION_HEADER = ('TypeA, TypeB, TypeC, TypeD, TypeCompute, Algorithm, Operator, '
                      'WorkSizePreference, LogLevel, Lengths, MemoryLayout, Modes, Alpha, Beta, '
                      'ElapsedMs, Problem Size(GFlops), TFlops/s, TotalGBytes, GBytes/s, Result, '
                      + BENCH_COLUMNS)
PERMUTE_HEADER = ('TypeIn, TypeCompute, Operators, LogLevel, Lengths, MemoryLayout, '
                  'PermutedOrder, Alpha, ElapsedMs, Problem Size(GFlops), TFlops/s, TotalGBytes, '
                  'GBytes/s, Result, ' + BENCH_COLUMNS)
REDUCTION_HEADER = ('TypeIn, TypeCompute, OperatorA, OperatorC, OperatorReduce, LogLevel, '
                    'Lengths, memoryLayout, ReOrder, Alpha, Beta, ElapsedMs, '
                    'Problem Size(GFlops), TFlops/s, TotalGBytes, GBytes/s, Result, '
                    + BENCH_COLUMNS)
CLOCKS = ', lowest-avg-freq, lowest-median-freq, avg-MCLK, median-MCLK'


def contraction_row(lengths, modes, ms, problem_class, compute='HIPTENSOR_COMPUTE_DESC_32F',
                    type_c='HIPTENSOR_R_32F', beta='[2] ', size=4, copies=1, clocks=None,
                    complex_=False, data='HIPTENSOR_R_32F'):
    a, b, d = parse = perf_model.parse_int_lists(lengths)
    extents = {}
    for tm, tl in zip(perf_model.parse_int_lists(modes), parse):
        extents.update(zip(tm, tl))
    flops = (8 if complex_ else 2)
    for value in extents.values():
        flops *= value
    elements = sum(len_product(t) for t in (a, b, d))
    bytes_moved = (elements + (len_product(d) if type_c != 'NONE_TYPE' else 0)) * size
    footprint = bytes_moved
    gflops = flops * 1e-9
    tflops = gflops / ms
    gbytes = bytes_moved / 1e9
    if type_c == 'HIPTENSOR_R_32F':
        type_c = data
    values = [data, data, type_c, data, compute,
              'HIPTENSOR_ALGO_DEFAULT', '[ HIPTENSOR_OP_IDENTITY ]', 'HIPTENSOR_WORKSPACE_DEFAULT',
              'HIPTENSOR_LOG_LEVEL_ERROR', lengths, 'HIPTENSOR_MEMORY_LAYOUT_COLUMN_MAJOR',
              modes + ' ', '[1] ', beta, f'{ms}', f'{gflops}', f'{tflops}', f'{gbytes}',
              f'{gbytes / (ms * 1e-3)}', 'BENCH', 'ck', 'Kernel<1; 2>', '1.5', f'{ms}',
              f'{ms}', f'{ms}', '0', '10', f'{footprint}', problem_class, f'{copies}']
    if clocks:
        values += [str(c) for c in clocks]
    return ', '.join(values)


def len_product(lengths):
    product = 1
    for value in lengths:
        product *= value
    return product


def permute_row(lengths, perm, ms, problem_class, size=4, copies=1):
    elements = len_product(perf_model.parse_int_lists(lengths)[0])
    gbytes = 2 * elements * size / 1e9
    return ', '.join(['HIPTENSOR_R_32F', 'HIPTENSOR_COMPUTE_DESC_32F', '[ HIPTENSOR_OP_IDENTITY]',
                      'HIPTENSOR_LOG_LEVEL_ERROR', lengths, 'HIPTENSOR_MEMORY_LAYOUT_DEFAULT',
                      perm, '1', f'{ms}', '0.001', '0.001', f'{gbytes}',
                      f'{gbytes / (ms * 1e-3)}', 'BENCH', 'ck', 'selected at the first execution',
                      '0.5', f'{ms}', f'{ms}', f'{ms}', '0', '10',
                      f'{2 * elements * size}', problem_class, f'{copies}'])


SKIPPED_CONTRACTION = ', '.join(['HIPTENSOR_R_64F'] * 4 + ['HIPTENSOR_COMPUTE_DESC_64F',
                                 'HIPTENSOR_ALGO_DEFAULT', '[ X ]', 'W', 'L', '[[2 2] [2 2] [2 2]]',
                                 'M', '[[0 2] [1 2] [0 1] ] ', '[1] ', '[0] ', 'n/a', 'n/a', 'n/a',
                                 'n/a', 'n/a', 'SKIPPED'] + ['n/a'] * 11)


@pytest.fixture
def results_dir(tmp_path):
    """A result set: contractions of every class, permutes, a reduction and a manifest."""
    out = tmp_path / 'run_a'
    out.mkdir()
    rows = [
        contraction_row('[[64 64] [64 64] [64 64]]', '[[0 2] [1 2] [0 1] ]', 0.05, 'canonical'),
        contraction_row('[[64 64] [64 64] [64 64]]', '[[2 0] [1 2] [1 0] ]', 0.08,
                        'gemm-transposed'),
        contraction_row('[[8 8 8 8] [8 8 8 8] [8 8 8 8]]', '[[0 4 1 5] [3 5 2 4] [0 1 2 3] ]',
                        0.07, 'interleaved'),
        contraction_row('[[12 24 16] [24 20] [16 12 20]]', '[[1 3 0] [3 2] [0 1 2] ]', 0.09,
                        'stride1-conflict', type_c='NONE_TYPE', beta='[0] '),
        SKIPPED_CONTRACTION,
    ]
    (out / 'contraction_bench__params.csv').write_text(CONTRACTION_HEADER + '\n'
                                                       + '\n'.join(rows) + '\n')
    permutes = [permute_row('[1024 1024 16] ', '[0 1 2] ', 0.2, 'identity'),
                permute_row('[1024 1024 16] ', '[2 1 0] ', 0.5, 'reversed'),
                permute_row('[64 64 4] ', '[0 2 1] ', 0.004, 'stride1-kept'),
                permute_row('[1024 1024 16] ', '[1 2 0] ', 0.4, 'general', copies=4)]
    (out / 'rank3_elementwise_permute_test__p.csv').write_text(PERMUTE_HEADER + '\n'
                                                              + '\n'.join(permutes) + '\n')
    reduction = ', '.join(['HIPTENSOR_R_32F', 'HIPTENSOR_COMPUTE_DESC_32F', 'HIPTENSOR_OP_IDENTITY',
                           'HIPTENSOR_OP_IDENTITY', 'HIPTENSOR_OP_ADD', 'L', '[512 512 64] ', 'M',
                           '[0 1] ', '1', '0', '0.2', '0.0168', '0.084', '0.068', '340', 'BENCH',
                           'ck', 'k', '1', '0.2', '0.2', '0.2', '0', '10', '68000000',
                           'fastest-kept', '1'])
    (out / 'rank3_reduction_test__r.csv').write_text(REDUCTION_HEADER + '\n' + reduction + '\n')
    (out / 'manifest.json').write_text('{"arch": "gfx942"}\n')
    return out


def test_detect_operation_and_read(results_dir):
    operation, rows = perf_model.read_results(results_dir / 'contraction_bench__params.csv')
    assert operation == perf_model.CONTRACTION
    assert len(rows) == 5
    assert rows[0]['Lengths'] == '[[64 64] [64 64] [64 64]]'
    assert [perf_model.is_measured(r) for r in rows] == [True] * 4 + [False]
    assert perf_model.read_results(results_dir / 'rank3_reduction_test__r.csv')[0] \
        == perf_model.REDUCTION
    assert perf_model.read_results(results_dir / 'rank3_elementwise_permute_test__p.csv')[0] \
        == perf_model.PERMUTE
    assert perf_model.detect_operation(['PermutedOrder', 'Alpha', 'Gamma']) == perf_model.BINARY
    assert perf_model.detect_operation(['PermutedOrder', 'Beta', 'Gamma']) == perf_model.TRINARY


def test_read_skips_repeated_headers(tmp_path):
    path = tmp_path / 'twice.csv'
    row = permute_row('[8 8] ', '[1 0] ', 0.01, 'reversed')
    path.write_text('\n'.join([PERMUTE_HEADER, row, PERMUTE_HEADER, row]) + '\n')
    assert len(perf_model.read_results(path)[1]) == 2


def test_tensor_benchmark_column_names(results_dir):
    # tensor-benchmark spells two columns differently; its results must model the same
    path = results_dir / 'contraction_bench__params.csv'
    lines = path.read_text().splitlines()
    tb = results_dir / 'tb.csv'
    tb.write_text('\n'.join([lines[0].replace('Problem Size(GFlops)', 'Problem Size (GFlops)')
                                      .replace('TotalGBytes', 'Total GBytes')]
                             + [line.replace(', BENCH,', ', CUTENSOR_BENCH,') for line in lines[1:]])
                  + '\n')
    machine = perf_model.Machine.from_dict({'gbps': 1000, 'peak_gflops': {'f32': 50000}})
    for ours, theirs in zip(perf_model.read_results(path)[1], perf_model.read_results(tb)[1]):
        assert perf_model.is_measured(theirs) == perf_model.is_measured(ours)
        if perf_model.is_measured(ours):
            assert theirs['Result'] == 'CUTENSOR_BENCH'
            metrics = perf_model.result_metrics(perf_model.CONTRACTION, theirs, machine, 1, 1)
            assert metrics['intensity'] and metrics['ceiling'] < 50000


def test_gemm_shape_from_modes():
    # D[m0 m1 n0] = A[m0 m1 k] B[n0 k] -> M = 16 * 8, N = 12, K = 24
    row = {'Lengths': '[[16 8 24] [12 24] [16 8 12]]', 'Modes': '[[0 1 4] [2 4] [0 1 2] ] '}
    assert perf_model.gemm_shape(row) == (128, 12, 24)
    # TCCG abcd-aebf-dfce, every extent 8: M = a*b... free in A: a, b; in B: d, c; K: e, f
    row = {'Lengths': '[[8 8 8 8] [8 8 8 8] [8 8 8 8]]',
           'Modes': '[[0 4 1 5] [3 5 2 4] [0 1 2 3] ]'}
    assert perf_model.gemm_shape(row) == (64, 64, 64)
    assert perf_model.gemm_shape({'Lengths': '', 'Modes': ''}) is None


def test_ceilings_and_clock_scaling():
    machine = perf_model.Machine(gbps=1000, peak_gflops={'f32': 50000}, sclk_peak_mhz=2000,
                                 mclk_max_mhz=1000)
    # intensity 10 FLOP/byte: bandwidth bound at 10 x 1000 = 10000 GFLOP/s
    row = {'TypeCompute': 'HIPTENSOR_COMPUTE_DESC_32F', 'Problem Size(GFlops)': '10',
           'TotalGBytes': '1', 'TFlops/s': '5', 'GBytes/s': '500', 'FootprintBytes': '1e9',
           'OperandCopies': '1'}
    metrics = perf_model.result_metrics(perf_model.CONTRACTION, row, machine)
    assert metrics['intensity'] == pytest.approx(10)
    assert metrics['ceiling'] == pytest.approx(10000)
    assert metrics['efficiency'] == pytest.approx(0.5)
    # at half the memory clock the bandwidth ceiling halves
    row.update({'lowest-avg-freq': '1000', 'avg-MCLK': '500'})
    metrics = perf_model.result_metrics(perf_model.CONTRACTION, row, machine)
    assert metrics['ceiling'] == pytest.approx(5000)
    # high intensity: compute bound, scaled by the engine clock (half the peak clock)
    row.update({'Problem Size(GFlops)': '1000'})
    metrics = perf_model.result_metrics(perf_model.CONTRACTION, row, machine)
    assert metrics['ceiling'] == pytest.approx(25000)
    # explicit scales win over the sampled clocks
    metrics = perf_model.result_metrics(perf_model.CONTRACTION, row, machine, clock_scale=1.0,
                                        mclk_scale=1.0)
    assert metrics['ceiling'] == pytest.approx(50000)
    # complex compute uses the real peak of its width
    row['TypeCompute'] = 'HIPTENSOR_COMPUTE_DESC_C32F'
    assert perf_model.result_metrics(perf_model.CONTRACTION, row, machine)['peak_key'] == 'f32'


def test_peak_and_series_keys():
    def row(data, compute):
        return {'TypeA': f'HIPTENSOR_{data}', 'TypeCompute': f'HIPTENSOR_COMPUTE_DESC_{compute}'}
    # 16-bit data runs on the 16-bit matrix instructions, also with an f32 compute type
    assert perf_model.peak_key(row('R_16F', '32F')) == 'f16'
    assert perf_model.peak_key(row('R_16BF', '32F')) == 'bf16'
    assert perf_model.peak_key(row('R_32F', '32F')) == 'f32'
    assert perf_model.peak_key(row('C_32F', 'C32F')) == 'f32'
    assert perf_model.peak_key(row('C_64F', 'C64F')) == 'f64'
    assert perf_model.series_key(row('R_16F', '32F')) == 'f16-compute-f32'
    assert perf_model.series_key(row('R_16F', '16F')) == 'f16'
    assert perf_model.series_key(row('C_32F', 'C32F')) == 'cf32'
    assert perf_model.series_key({'TypeIn': 'HIPTENSOR_R_64F',
                                  'TypeCompute': 'HIPTENSOR_COMPUTE_DESC_64F'}) == 'f64'
    machine = perf_model.Machine(gbps=1000, peak_gflops={'f16': 80000, 'f32': 20000},
                                 vector_peak_gflops={'f32': 5000})
    metrics = perf_model.result_metrics(perf_model.CONTRACTION, dict(
        row('R_16F', '32F'), **{'Problem Size(GFlops)': '1000', 'TotalGBytes': '1',
                                'TFlops/s': '1'}), machine)
    assert metrics['ceiling'] == pytest.approx(80000)
    assert machine.peak('f32', vector=True) == 5000
    with pytest.raises(ValueError):
        perf_model.Machine(vector_peak_gflops={'fp8': 1})


def test_curve_size_and_grid_axes():
    contraction = {'Lengths': '[[64 16] [32 16] [64 32]]', 'Modes': '[[0 2] [1 2] [0 1] ]'}
    assert perf_model.curve_size(perf_model.CONTRACTION, contraction) == \
        pytest.approx((64 * 32 * 16) ** (1 / 3))
    assert perf_model.grid_axes(perf_model.CONTRACTION, contraction) == \
        (pytest.approx(math.sqrt(64 * 32)), 16)
    assert perf_model.curve_size(perf_model.PERMUTE, {'TotalGBytes': '0.5'}) == 5e8
    assert perf_model.grid_axes(perf_model.PERMUTE, {'Lengths': '[8 4] '}) == (8, 4)
    assert perf_model.grid_axes(perf_model.PERMUTE, {'Lengths': '[8 4 2] '}) is None
    # reductions: (kept, reduced)
    assert perf_model.grid_axes(perf_model.REDUCTION, {'Lengths': '[8 4] ',
                                                       'ReOrder': '[1] '}) == (4, 8)
    assert perf_model.grid_axes(perf_model.REDUCTION, {'Lengths': '[8 4] ',
                                                       'ReOrder': '[] '}) is None


def test_memory_bound_ceiling_partitions_and_per_xcd_clocks():
    machine = perf_model.Machine(gbps=1000, mclk_max_mhz=1000, partitions=2)
    row = {'GBytes/s': '250', 'avg-freq_0': '1500', 'avg-freq_1': '1400', 'avg-MCLK': '1000'}
    metrics = perf_model.result_metrics(perf_model.PERMUTE, row, machine)
    assert metrics['ceiling'] == pytest.approx(500)
    assert metrics['efficiency'] == pytest.approx(0.5)
    assert perf_model.row_clocks(row) == (1400, 1000)


def test_cache_residency_counts_the_copies():
    machine = perf_model.Machine(l2_mb=4, mall_mb=4)
    small = {'FootprintBytes': str(2**20), 'OperandCopies': '1'}
    assert perf_model.result_metrics(perf_model.PERMUTE, small, machine)['cache_resident']
    flushed = dict(small, OperandCopies='32')
    assert not perf_model.result_metrics(perf_model.PERMUTE, flushed, machine)['cache_resident']
    assert perf_model.result_metrics(perf_model.PERMUTE, small)['cache_resident'] is None


def test_machine_file_and_overrides(tmp_path):
    path = tmp_path / 'machine.yaml'
    path.write_text('gbps: 2000\npeak_gflops: {f16: 100000, f32: 20000}\nl2_mb: 16\n')
    machine = perf_model.load_machine(path, gbps=3000, peak_gflops={'f32': 30000})
    assert machine.gbps == 3000
    assert machine.peak_gflops == {'f16': 100000, 'f32': 30000}
    assert machine.l2_mb == 16
    assert perf_model.load_machine(arch='gfx942').gbps == perf_model.GBPS_BY_ARCH['gfx942']
    assert perf_model.load_machine(arch='gfx9999').gbps is None
    with pytest.raises(ValueError):
        perf_model.parse_peak_gflops('fp8=1')


def test_problem_key_ignores_results_and_clocks():
    a = {'Lengths': '[2 2]', 'ElapsedMs': '1', 'KernelName': 'x', 'avg-MCLK': '100'}
    b = {'Lengths': '[2 2]', 'ElapsedMs': '2', 'KernelName': 'y', 'avg-MCLK': '200'}
    assert perf_model.problem_key(a) == perf_model.problem_key(b)
    # the same problem as hipTensor and tensor-benchmark write it, each with its own algorithm
    hiptensor = {'Operators': '[ HIPTENSOR_OP_IDENTITY]', 'memoryLayout': 'COLUMN_MAJOR',
                 'Modes': '[[0 2] [1 2] [0 1] ]', 'Algorithm': 'HIPTENSOR_ALGO_ACTOR_CRITIC'}
    cutensor = {'Operators': '[HIPTENSOR_OP_IDENTITY]', 'MemoryLayout': 'COLUMN_MAJOR',
                'Modes': '[[0 2] [1 2] [0 1]]', 'Algorithm': 'HIPTENSOR_ALGO_DEFAULT'}
    assert perf_model.problem_key(hiptensor) == perf_model.problem_key(cutensor)
    assert perf_model.problem_key(dict(cutensor, Modes='[[2 0] [1 2] [0 1]]')) \
        != perf_model.problem_key(cutensor)


# ------------------------------------------------------------------------------------------
# hiptensor_bench.py


def test_parse_ctest_file(tmp_path):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    (bench / 'CTestTestfile.cmake').write_text(
        'add_test("contraction_bench canonical bench" "../../contraction_bench" -y '
        '../configs/bench/01_contraction/canonical.yaml -v OFF --hot_runs 5 '
        '--cold_runs 1)\n'
        'set_tests_properties("contraction_bench canonical bench" PROPERTIES SKIP_REGULAR_EXPRESSION "x")\n')
    entries = hiptensor_bench.parse_ctest_file(bench / 'CTestTestfile.cmake')
    assert len(entries) == 1
    name, executable, arguments, skip = entries[0]
    assert name == 'contraction_bench canonical bench'
    assert executable == str((tmp_path / 'bin' / 'contraction_bench').resolve())
    config = hiptensor_bench.config_of(arguments)
    assert config.endswith('bin/hiptensor/configs/bench/01_contraction/canonical.yaml')
    assert hiptensor_bench.output_name(name, arguments) == \
        'contraction_bench__canonical.csv'

    args = argparse.Namespace(hot_runs=7, cold_runs=2, min_bench_ms=50, flush_batch_count=1,
                              flush_mb=256, output_dir='/tmp/out', plan_cache_file=None)
    command = hiptensor_bench.bench_command(executable, arguments, Path('/tmp/o.csv'), args)
    assert command.count('--hot_runs') == 1 and command[command.index('--hot_runs') + 1] == '7'
    assert command[command.index('--flush_memory_size') + 1] == str(256 * 2**20)
    assert '-y' in command and command.count('-v') == 1
    # the plan cache file: in the output directory by default, given, or none
    assert command[command.index('--plan_cache_file') + 1] == '/tmp/out/plan_cache.bin'
    args.plan_cache_file = '/tmp/gpu.bin'
    command = hiptensor_bench.bench_command(executable, arguments, Path('/tmp/o.csv'), args)
    assert command[command.index('--plan_cache_file') + 1] == '/tmp/gpu.bin'
    args.plan_cache_file = 'none'
    command = hiptensor_bench.bench_command(executable, arguments, Path('/tmp/o.csv'), args)
    assert '--plan_cache_file' not in command


def test_ctest_labels_select_entries(tmp_path, capsys):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    write_ctest(bench, [('quick', str(tmp_path / 'a.yaml')), ('slow', str(tmp_path / 'b.yaml'))])
    with open(bench / 'CTestTestfile.cmake', 'a') as handle:
        handle.write('set_tests_properties("quick bench" PROPERTIES LABELS "bench;bench-quick")\n'
                     'set_tests_properties("slow bench" PROPERTIES LABELS "bench")\n')
    assert hiptensor_bench.ctest_labels(bench / 'CTestTestfile.cmake') == {
        'quick bench': ['bench', 'bench-quick'], 'slow bench': ['bench']}
    assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir',
                                 str(tmp_path / 'out'), '--dry-run', '--label', 'bench-quick']) == 0
    printed = capsys.readouterr().out
    assert '[1/1] quick bench' in printed and 'slow' not in printed


def test_plan_cache_file_per_library_build(tmp_path, monkeypatch):
    args = argparse.Namespace(plan_cache_file=None, output_dir=str(tmp_path))
    assert hiptensor_bench.plan_cache_file(args).name == 'plan_cache.bin'
    library = tmp_path / 'libhiptensor.so.1'
    library.write_bytes(b'build 1')
    args.library_tag = hiptensor_bench.library_tag(library)
    first = hiptensor_bench.plan_cache_file(args)
    assert first.name == f'plan_cache_{args.library_tag}.bin'
    # a rebuild changes the size or modification time, and so the file
    library.write_bytes(b'build 2, longer')
    assert hiptensor_bench.library_tag(library) != args.library_tag
    # a given file is used as is
    args.plan_cache_file = str(tmp_path / 'mine.bin')
    assert hiptensor_bench.plan_cache_file(args).name == 'mine.bin'
    # the library is the one ldd reports
    class Done:
        stdout = f'\tlibhiptensor.so.1 => {library} (0x00007f)\n\tlibc.so.6 => /x (0x1)\n'
    monkeypatch.setattr(hiptensor_bench.subprocess, 'run', lambda *a, **k: Done())
    assert hiptensor_bench.hiptensor_library('client') == library.resolve()


def test_bench_environment():
    args = argparse.Namespace(freq=True, freq_all=False, backend='rocke')
    env = hiptensor_bench.bench_environment(args, 'HIPTENSOR')
    assert env['HIPTENSOR_BENCH_FREQ'] == '1' and env['HIPTENSOR_BACKEND'] == 'rocke'


def test_gemm_key_and_commands():
    row = {'TypeA': 'HIPTENSOR_R_16F', 'TypeB': 'HIPTENSOR_R_16F', 'TypeC': 'NONE_TYPE',
           'TypeD': 'HIPTENSOR_R_16F', 'TypeCompute': 'HIPTENSOR_COMPUTE_DESC_32F',
           'Lengths': '[[16 8 24] [12 24] [16 8 12]]', 'Modes': '[[0 1 4] [2 4] [0 1 2] ]',
           'Beta': '[2] '}
    key = hiptensor_bench.gemm_key(row)
    assert key[5:] == ('128', '12', '24', '1')  # scale contraction: beta 0
    args = argparse.Namespace(hot_runs=5, cold_runs=1, flush_batch_count=1, flush_mb=0)
    command = hiptensor_bench.gemm_command('hipblaslt', 'hipblaslt-bench', key, args, 7)
    assert command[command.index('-m') + 1] == '128'
    assert command[command.index('--compute_type') + 1] == 'f32_r'
    assert command[command.index('--c_type') + 1] == 'f16_r'
    assert command[command.index('-i') + 1] == '7'
    assert command[command.index('--use_gpu_timer') + 1] == 'true'
    command = hiptensor_bench.gemm_command('rocblas', 'rocblas-bench', key, args, 5)
    assert command[command.index('-f') + 1] == 'gemm_ex'
    assert command[command.index('--compute_type') + 1] == 'f32_r'
    assert command[command.index('--lda') + 1] == '128'
    assert command[command.index('--ldb') + 1] == '24'
    complex_key = ('HIPTENSOR_C_32F',) * 4 + ('HIPTENSOR_COMPUTE_DESC_C32F', '8', '8', '8', '0')
    assert hiptensor_bench.gemm_command('hipblaslt', 'x', complex_key, args, 5) is None
    command = hiptensor_bench.gemm_command('rocblas', 'x', complex_key, args, 5)
    assert command[command.index('--compute_type') + 1] == 'f32_c'


def test_gemm_types_and_flush_mapping():
    def key(data, compute, c=None):
        return (data, data, c or data, data, compute, '64', '64', '64', '0')
    # every tensor of one type; 16-bit data accumulates in f32 for both tools
    assert hiptensor_bench.gemm_types(key('HIPTENSOR_R_16F', 'HIPTENSOR_COMPUTE_DESC_16F')) \
        == ('f16_r', 'f32_r')
    assert hiptensor_bench.gemm_types(key('HIPTENSOR_R_16BF', 'HIPTENSOR_COMPUTE_DESC_32F')) \
        == ('bf16_r', 'f32_r')
    # no GEMM equivalent
    assert hiptensor_bench.gemm_types(key('HIPTENSOR_R_64F', 'HIPTENSOR_COMPUTE_DESC_32F')) is None
    assert hiptensor_bench.gemm_types(key('HIPTENSOR_R_32F', 'HIPTENSOR_COMPUTE_DESC_16F')) is None
    assert hiptensor_bench.gemm_types(key('HIPTENSOR_R_32F', 'HIPTENSOR_COMPUTE_DESC_32F',
                                          c='HIPTENSOR_R_16F')) is None
    # flushing: rocBLAS takes the same options; hipBLASLt rotates through --rotating MB
    args = argparse.Namespace(hot_runs=5, cold_runs=1, flush_batch_count=4, flush_mb=0)
    bf16 = key('HIPTENSOR_R_16BF', 'HIPTENSOR_COMPUTE_DESC_32F')
    command = hiptensor_bench.gemm_command('rocblas', 'x', bf16, args, 5)
    assert command[command.index('--flush_batch_count') + 1] == '4'
    command = hiptensor_bench.gemm_command('hipblaslt', 'x', bf16, args, 5)
    # 4 copies of A, B, C and D: 4 x 2 bytes x 4 x 64 x 64 = 128 KiB -> 1 MB
    assert command[command.index('--rotating') + 1] == '1'
    args.flush_batch_count, args.flush_mb = 1, 256
    command = hiptensor_bench.gemm_command('hipblaslt', 'x', bf16, args, 5)
    assert command[command.index('--rotating') + 1] == '256'
    args.flush_mb = 0.5  # rounded up, not truncated to no flushing
    command = hiptensor_bench.gemm_command('hipblaslt', 'x', bf16, args, 5)
    assert command[command.index('--rotating') + 1] == '1'


FAKE_ROCBLAS = r'''#!/usr/bin/env python3
import sys
args = sys.argv[1:]
iters = int(args[args.index('-i') + 1])
open(sys.argv[0] + '.calls', 'a').write(str(iters) + '\n')
print('transA,transB,M,N,K,rocblas-Gflops,us')
print('N,N,64,64,64,123.5,20')
'''
FAKE_FAILING = r'''#!/usr/bin/env python3
import sys
print('unknown option --use_gpu_timer', file=sys.stderr)
sys.exit(1)
'''


def test_gemm_baseline_with_fake_tools(results_dir, tmp_path, capsys):
    # rocblas-bench comes first; when it fails, hipblaslt-bench times the shape
    assert hiptensor_bench.GEMM_TOOLS[0] == 'rocblas'
    tools = tmp_path / 'tools'
    tools.mkdir()
    for name, body in (('rocblas-bench', FAKE_FAILING), ('hipblaslt-bench', FAKE_ROCBLAS)):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    code = hiptensor_bench.main(['gemm', '--output-dir', str(results_dir), '--blas-bench-dir',
                                 str(tools), '--hot-runs', '3', '--min-bench-ms', '1'])
    assert code == 0
    baseline = hiptensor_bench.read_gemm_baseline(results_dir)
    # four contractions, two GEMM shapes: three of them are 64 x 64 x 64 with the same types
    assert len(baseline) == 2
    assert all(row['Tool'] == 'hipblaslt' and row['GFlops'] == '123.5'
               for row in baseline.values())
    # 20 us per call: a first run of 3 calls, then 50 calls to reach 1 ms
    calls = (tools / 'hipblaslt-bench.calls').read_text().split()
    assert calls[:2] == ['3', '50'] and all(row['Iterations'] == '50' for row in baseline.values())
    assert 'rocblas failed' in capsys.readouterr().err


def test_gemm_baseline_keeps_the_first_run_when_the_second_fails(results_dir, tmp_path):
    tools = tmp_path / 'tools'
    tools.mkdir()
    # times 3 calls, then fails the longer run
    body = FAKE_ROCBLAS.replace("iters = int(args[args.index('-i') + 1])",
                                "iters = int(args[args.index('-i') + 1])\n"
                                "if iters != 3: sys.exit(1)")
    (tools / 'rocblas-bench').write_text(body)
    (tools / 'rocblas-bench').chmod(0o755)
    assert hiptensor_bench.main(['gemm', '--output-dir', str(results_dir), '--blas-bench-dir',
                                 str(tools), '--hot-runs', '3', '--min-bench-ms', '1',
                                 '--gemm-baseline', 'rocblas']) == 0
    baseline = hiptensor_bench.read_gemm_baseline(results_dir)
    assert len(baseline) == 2
    assert all(row['GFlops'] == '123.5' and row['Iterations'] == '3' for row in baseline.values())


def test_gemm_baseline_with_a_custom_tool(results_dir, tmp_path):
    # another project's GEMM client with hipblaslt-bench's options and its own clock variable
    tool = tmp_path / 'my_gemm'
    tool.write_text(r'''#!/usr/bin/env python3
import os, sys
assert os.environ.get('MY_BENCH_FREQ') == '1' and '--a_type' in sys.argv
print('[0]:transA,transB,M,N,K,my-Gflops,us,lowest-avg-freq,avg-MCLK')
print('[0]:N,N,64,64,64,99.5,20,1500,1200')
''')
    tool.chmod(0o755)
    parser = argparse.ArgumentParser()
    hiptensor_bench.add_run_options(parser, 'MY')
    args = parser.parse_args(['--output-dir', str(results_dir), '--freq', '--min-bench-ms', '0'])
    tools = [hiptensor_bench.GemmTool('mine', str(tool), 'MY', 'hipblaslt')]
    assert hiptensor_bench.command_gemm(args, tools) == 0
    baseline = hiptensor_bench.read_gemm_baseline(results_dir)
    assert len(baseline) == 2
    assert all(row['Tool'] == 'mine' and row['GFlops'] == '99.5'
               and row['lowest-avg-freq'] == '1500' for row in baseline.values())


def test_gemm_baseline_uses_the_options_of_each_entry(results_dir, tmp_path, capsys):
    # The contractions ran with 3 hot runs and no minimum time (manifest.json): their GEMMs
    # use those options, not the command line's
    import json
    (results_dir / 'manifest.json').write_text(json.dumps({'arch': 'gfx942', 'entries': [
        {'name': 'contraction', 'csv': 'contraction_bench__params.csv', 'date': '2026-12-01',
         'options': {'hot_runs': 3, 'cold_runs': 2, 'min_bench_ms': 0, 'flush_batch_count': 4,
                     'flush_mb': 0, 'freq': False, 'freq_all': False}}]}))
    tools = tmp_path / 'tools'
    tools.mkdir()
    (tools / 'rocblas-bench').write_text(FAKE_ROCBLAS)
    (tools / 'rocblas-bench').chmod(0o755)
    assert hiptensor_bench.main(['gemm', '--output-dir', str(results_dir), '--blas-bench-dir',
                                 str(tools), '--hot-runs', '20', '--min-bench-ms', '100',
                                 '--gemm-baseline', 'rocblas']) == 0
    baseline = hiptensor_bench.read_gemm_baseline(results_dir)
    assert len(baseline) == 2
    for row in baseline.values():
        command = row['Command'].split()
        assert row['Iterations'] == '3'
        assert command[command.index('-j') + 1] == '2'
        assert command[command.index('--flush_batch_count') + 1] == '4'
    assert (tools / 'rocblas-bench.calls').read_text().split() == ['3', '3']


def test_gemm_options_of_a_shape_measured_twice_are_the_latest(tmp_path, capsys):
    import json
    out = tmp_path / 'out'
    out.mkdir()
    row = contraction_row('[[64 64] [64 64] [64 64]]', '[[0 2] [1 2] [0 1] ]', 0.05, 'canonical')
    entries = []
    for name, date, hot_runs in (('new', '2026-12-02', 7), ('old', '2026-12-01', 3)):
        (out / f'{name}.csv').write_text(CONTRACTION_HEADER + '\n' + row + '\n')
        entries.append({'name': name, 'csv': f'{name}.csv', 'date': date,
                        'options': {'hot_runs': hot_runs}})
    (out / 'manifest.json').write_text(json.dumps({'entries': entries}))
    chosen = list(hiptensor_bench.gemm_options(out).values())
    assert [entry['name'] for entry in chosen] == ['new']
    assert 'different options' in capsys.readouterr().err
    args = argparse.Namespace(hot_runs=5, cold_runs=1)
    assert hiptensor_bench.entry_args(args, chosen[0]).hot_runs == 7
    assert hiptensor_bench.entry_args(args, None).hot_runs == 5
    assert hiptensor_bench.entry_args(args, {'options': {'hot_runs': None}}).hot_runs == 5


def test_failed_gemm_baseline_keeps_the_earlier_one(results_dir, tmp_path):
    (results_dir / hiptensor_bench.GEMM_BASELINE).write_text('earlier baseline\n')
    tools = tmp_path / 'tools'
    tools.mkdir()
    (tools / 'rocblas-bench').write_text(FAKE_FAILING)
    (tools / 'rocblas-bench').chmod(0o755)
    assert hiptensor_bench.main(['gemm', '--output-dir', str(results_dir), '--blas-bench-dir',
                                 str(tools), '--gemm-baseline', 'rocblas']) == 1
    assert (results_dir / hiptensor_bench.GEMM_BASELINE).read_text() == 'earlier baseline\n'
    assert not list(results_dir.glob('*.tmp'))


def test_gemm_baseline_without_tools(results_dir, tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', str(tmp_path))
    monkeypatch.setenv('ROCM_PATH', str(tmp_path))
    monkeypatch.setattr(hiptensor_bench, 'find_tool', lambda name, directory=None: None)
    assert hiptensor_bench.main(['gemm', '--output-dir', str(results_dir)]) == 1


def test_parse_bench_output():
    hipblaslt = ('Some banner\n'
                 '[0]:transA,transB,m,n,k,hipblaslt-Gflops,hipblaslt-GB/s,us\n'
                 '    N,N,128,12,24,1.5,3.2,8.1\n')
    assert hiptensor_bench.parse_bench_output(hipblaslt)['hipblaslt-Gflops'] == '1.5'
    rocblas = ('transA,transB,M,N,K,rocblas-Gflops,us,lowest-avg-freq,avg-MCLK\n'
               'N,N,64,64,64,2.25,40,2100,1300\n')
    values = hiptensor_bench.parse_bench_output(rocblas)
    assert values['us'] == '40' and values['avg-MCLK'] == '1300'
    assert hiptensor_bench.parse_bench_output('no results\n') is None


# ------------------------------------------------------------------------------------------
# hiptensor_plot.py


def write_gemm_baseline(results_dir, name='contraction_bench__params.csv', append=False):
    import csv
    _, rows = perf_model.read_results(results_dir / name)
    with open(results_dir / hiptensor_bench.GEMM_BASELINE, 'a' if append else 'w',
              newline='') as handle:
        writer = csv.writer(handle)
        if not append:
            writer.writerow(hiptensor_bench.GEMM_COLUMNS)
        for row in rows:
            key = hiptensor_bench.gemm_key(row)
            if key and perf_model.is_measured(row):
                writer.writerow(key + ('rocblas', '20', '10', '5', '', '', 'cmd'))


def test_report_writes_every_chart(results_dir, tmp_path):
    write_gemm_baseline(results_dir)
    machine = tmp_path / 'machine.yaml'
    machine.write_text('gbps: 1000\npeak_gflops: {f32: 20000}\nl2_mb: 4\n'
                       'vector_peak_gflops: {f32: 5000}\n')
    assert hiptensor_plot.main(['report', str(results_dir), '--machine-file', str(machine)]) == 0
    plots = results_dir / 'plots'
    for name in ('roofline_contraction_f32.png', 'roofline_contraction.csv',
                 'roofline_permute_f32.png', 'roofline_reduction_f32.png',
                 'perf_contraction_f32.png', 'perf_contraction.csv', 'perf_permute_f32.png',
                 'perf_reduction_f32.png', 'efficiency_contraction.png', 'efficiency_permute.png',
                 'efficiency_reduction.png', 'worst_contraction.csv', 'summary.csv'):
        assert (plots / name).exists(), name
    for name in ('gemm_ratio.png', 'bandwidth_permute.png', 'sweep_permute.png'):
        assert not (plots / name).exists(), name
    # the table holds the fraction of the ceiling and the GEMM ratio of every contraction
    table = (plots / 'efficiency_contraction.csv').read_text().splitlines()
    assert len(table) == 1 + 4
    assert 'PercentOfCeiling' in table[0] and 'GemmRatio' in table[0]
    assert all(line.split(',')[16] for line in table[1:])  # every contraction has a GEMM
    summary = (plots / 'summary.csv').read_text()
    assert 'contraction,f32,canonical,1,' in summary


def test_report_without_machine_description(results_dir):
    # no ceilings: rooflines and curves without lines, no efficiency charts
    (results_dir / 'manifest.json').write_text('{"arch": "unknown"}\n')
    assert hiptensor_plot.main(['report', str(results_dir)]) == 0
    plots = results_dir / 'plots'
    assert (plots / 'roofline_contraction_f32.png').exists()
    assert (plots / 'perf_contraction_f32.png').exists()
    assert not (plots / 'efficiency_contraction.png').exists()


def sweep_results(out, gemm=True):
    """A bench-sweep result set: square GEMM sweeps of two layouts, a M = N x K grid in f16
    with f32 compute, a transpose grid and a reduction grid."""
    out.mkdir()
    rows = []
    for size in (256, 512, 1024, 2048):
        lengths = f'[[{size} {size}] [{size} {size}] [{size} {size}]]'
        rows.append(contraction_row(lengths, '[[0 2] [1 2] [0 1] ]', size**3 * 2e-12,
                                    'canonical'))
        rows.append(contraction_row(lengths, '[[2 0] [2 1] [0 1] ]', size**3 * 4e-12,
                                    'gemm-transposed'))
    (out / 'contraction_bench__sweep_gemm.csv').write_text(CONTRACTION_HEADER + '\n'
                                                           + '\n'.join(rows) + '\n')
    grid = []
    for mn in (256, 512, 1024):
        for k in (64, 256, 1024):
            grid.append(contraction_row(f'[[{mn} {k}] [{mn} {k}] [{mn} {mn}]]',
                                        '[[0 2] [1 2] [0 1] ]', mn * mn * k * 1e-11,
                                        'canonical', data='HIPTENSOR_R_16F', size=2))
    (out / 'contraction_bench__sweep_gemm_grid.csv').write_text(CONTRACTION_HEADER + '\n'
                                                                + '\n'.join(grid) + '\n')
    permutes = [permute_row(f'[{a} {b}] ', '[1 0] ', a * b * 1e-8, 'reversed')
                for a in (256, 1024, 4096) for b in (256, 1024, 4096)]
    (out / 'rank2_elementwise_permute_test__sweep_permute_rank2_10.csv').write_text(
        PERMUTE_HEADER + '\n' + '\n'.join(permutes) + '\n')
    reductions = []
    for kept in (0, 1):
        for a in (256, 1024, 4096):
            for b in (256, 1024, 4096):
                gbytes = a * b * 4 / 1e9
                ms = a * b * 1e-8
                reductions.append(', '.join([
                    'HIPTENSOR_R_32F', 'HIPTENSOR_COMPUTE_DESC_32F', 'HIPTENSOR_OP_IDENTITY',
                    'HIPTENSOR_OP_IDENTITY', 'HIPTENSOR_OP_ADD', 'L', f'[{a} {b}] ', 'M',
                    f'[{kept}] ', '1', '0', f'{ms}', f'{gbytes / 4}', f'{gbytes / 4 / ms}',
                    f'{gbytes}', f'{gbytes / (ms * 1e-3)}', 'BENCH', 'ck', 'k', '1', f'{ms}',
                    f'{ms}', f'{ms}', '0', '10', f'{a * b * 4}',
                    'fastest-kept' if kept == 0 else 'fastest-reduced', '1']))
    (out / 'rank2_reduction_test__sweep_reduction_rank2.csv').write_text(
        REDUCTION_HEADER + '\n' + '\n'.join(reductions) + '\n')
    if gemm:
        write_gemm_baseline(out, 'contraction_bench__sweep_gemm.csv')
        write_gemm_baseline(out, 'contraction_bench__sweep_gemm_grid.csv', append=True)
    return out


def test_report_curves_and_heatmaps_of_sweeps(tmp_path):
    out = sweep_results(tmp_path / 'sweep')
    machine = tmp_path / 'machine.yaml'
    machine.write_text('gbps: 1000\npeak_gflops: {f16: 80000, f32: 20000}\nl2_mb: 4\n')
    assert hiptensor_plot.main(['report', str(out), '--machine-file', str(machine)]) == 0
    plots = out / 'plots'
    for name in ('perf_contraction_f32.png', 'perf_contraction_f16-compute-f32.png',
                 'heatmap_contraction_f16-compute-f32_canonical_ceiling.png',
                 'heatmap_contraction_f16-compute-f32_canonical_gemm.png',
                 'heatmap_permute_f32_reversed_ceiling.png',
                 'heatmap_reduction_f32_fastest-kept_ceiling.png',
                 'heatmap_reduction_f32_fastest-reduced_ceiling.png', 'heatmap_contraction.csv'):
        assert (plots / name).exists(), name
    # a GEMM curve in the contraction curves, and one line per sweep layout
    perf = (plots / 'perf_contraction.csv').read_text().splitlines()
    assert sum(1 for line in perf if line.startswith('gemm,f32,')) == 4
    heat = (plots / 'heatmap_contraction.csv').read_text().splitlines()
    grid = [line for line in heat if line.startswith('f16-compute-f32,canonical,Percent')]
    assert len(grid) == 9
    # f16 data with f32 compute is measured against the f16 peak
    rows = [line.split(',') for line in
            (plots / 'efficiency_contraction.csv').read_text().splitlines()[1:]]
    f16 = [r for r in rows if r[2] == 'f16-compute-f32']
    assert f16 and all(float(r[13]) <= 80000 + 1e-6 for r in f16)
    assert any(float(r[13]) > 20000 for r in f16)


def test_report_without_gemm_baseline_draws_no_gemm_heatmap(tmp_path):
    out = sweep_results(tmp_path / 'sweep', gemm=False)
    machine = tmp_path / 'machine.yaml'
    machine.write_text('gbps: 1000\npeak_gflops: {f16: 80000, f32: 20000}\n')
    assert hiptensor_plot.main(['report', str(out), '--machine-file', str(machine)]) == 0
    plots = out / 'plots'
    assert (plots / 'heatmap_contraction_f16-compute-f32_canonical_ceiling.png').exists()
    assert not list(plots.glob('heatmap_*_gemm.png'))


def test_layouts_and_aspects():
    assert hiptensor_plot.index_string([[0, 2], [1, 2], [0, 1]]) == 'ab-ac-bc'
    assert hiptensor_plot.index_string([[3, 1, 4, 0], [4, 2], [0, 1, 2, 3]]) == 'abcd-dbea-ec'
    row = {'Lengths': '[[64 32] [64 32] [64 64]]', 'Modes': '[[0 2] [1 2] [0 1] ]'}
    assert hiptensor_plot.aspect_of(perf_model.CONTRACTION, row) == (1, 1)
    assert hiptensor_plot.layout_of(perf_model.REDUCTION, {
        'Lengths': '[8 4] ', 'ReOrder': '[0] ', 'OperatorReduce': 'HIPTENSOR_OP_ADD'}) == \
        'rank 2 keep [0] add'
    assert hiptensor_plot.aspect_of(perf_model.PERMUTE, {'Lengths': '[64 256 64] '}) == (2, 0)


def test_compare(results_dir, tmp_path):
    other = tmp_path / 'run_b'
    other.mkdir()
    for path in results_dir.glob('*.csv'):
        # B is twice as slow: double ElapsedMs (column 15 of a contraction row, 9 of a permute)
        lines = path.read_text().splitlines()
        operation = perf_model.detect_operation([c.strip() for c in lines[0].split(',')])
        column = {perf_model.CONTRACTION: 14, perf_model.PERMUTE: 8,
                  perf_model.REDUCTION: 11}[operation]
        out = [lines[0]]
        for line in lines[1:]:
            fields = line.split(', ')
            if fields[column] != 'n/a':
                fields[column] = str(2 * float(fields[column]))
            out.append(', '.join(fields))
        (other / path.name).write_text('\n'.join(out) + '\n')
    assert hiptensor_plot.main(['compare', str(results_dir), str(other)]) == 0
    table = (results_dir / 'compare_run_b' / 'speedup_contraction.csv').read_text().splitlines()
    assert len(table) == 1 + 4
    assert all(line.endswith(',2') for line in table[1:])


def test_run_dry_run_with_a_custom_entry(tmp_path, capsys):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    config = tmp_path / 'problems.yaml'
    config.write_text('---\n')
    assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--binary',
                                 'contraction_bench', '--config', str(config), '--output-dir',
                                 str(tmp_path / 'out'), '--dry-run', '--flush-mb', '64',
                                 '--freq']) == 0
    printed = capsys.readouterr().out
    assert str((tmp_path / 'bin' / 'contraction_bench').resolve()) in printed
    assert '--flush_memory_size 67108864' in printed and str(config) in printed


def test_gemm_key_with_the_client_labels():
    # The clients print HIP_TYPE_NONE for a scale contraction's C; a zero beta with a real C
    # also means C is not read.
    base = {'TypeA': 'HIPTENSOR_R_32F', 'TypeB': 'HIPTENSOR_R_32F', 'TypeD': 'HIPTENSOR_R_32F',
            'TypeCompute': 'HIPTENSOR_COMPUTE_DESC_32F',
            'Lengths': '[[4 4] [4 4] [4 4]]', 'Modes': '[[0 2] [1 2] [0 1] ] '}
    assert hiptensor_bench.gemm_key(dict(base, TypeC='HIP_TYPE_NONE', Beta='[2] '))[-1] == '1'
    assert hiptensor_bench.gemm_key(dict(base, TypeC='HIPTENSOR_R_32F', Beta='[0] '))[-1] == '1'
    assert hiptensor_bench.gemm_key(dict(base, TypeC='HIPTENSOR_R_32F', Beta='[2] '))[-1] == '0'
    # a batched mode (in A, B and D) has no equal-size GEMM
    batched = dict(base, TypeC='HIP_TYPE_NONE', Beta='[0] ', Lengths='[[4 4 2] [4 4 2] [4 4 2]]',
                   Modes='[[0 2 9] [1 2 9] [0 1 9] ]')
    assert hiptensor_bench.gemm_key(batched) is None


FAKE_CLIENT = r'''#!/usr/bin/env python3
import sys
args = sys.argv[1:]
if 'unsupported' in ' '.join(args):
    print('HIPTENSOR_STATUS_ARCH_MISMATCH')
    sys.exit(1)
out = args[args.index('-o') + 1]
with open(out, 'a') as handle:
    handle.write(open(args[args.index('-y') + 1]).read())
'''


def write_ctest(bench, entries):
    lines = []
    for name, config in entries:
        lines.append(f'add_test("{name} bench" "../../fake_client" -y {config} -v OFF '
                     f'--hot_runs 5 --cold_runs 1)')
        lines.append(f'set_tests_properties("{name} bench" PROPERTIES SKIP_REGULAR_EXPRESSION '
                     f'"HIPTENSOR_STATUS_ARCH_MISMATCH;unsupported host device")')
    (bench / 'CTestTestfile.cmake').write_text('\n'.join(lines) + '\n')


def test_run_executes_entries_and_records_their_status(tmp_path):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    client = tmp_path / 'bin' / 'fake_client'
    client.write_text(FAKE_CLIENT)
    client.chmod(0o755)
    # the fake client copies its config to the CSV: give it a result file as config
    good = tmp_path / 'good.csv'
    good.write_text(PERMUTE_HEADER + '\n' + permute_row('[8 8] ', '[1 0] ', 0.01, 'reversed')
                    + '\n')
    write_ctest(bench, [('perm', str(good)), ('other', str(tmp_path / 'unsupported.yaml'))])
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'perm__good.csv').write_text('stale\n')  # replaced, not appended to
    code = hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir', str(out),
                                 '--gemm-baseline', 'none'])
    assert code == 0  # the unsupported entry is a skip, not a failure
    manifest = hiptensor_bench.read_manifest(out)
    statuses = {e['name']: e['status'] for e in manifest['entries']}
    assert statuses == {'perm bench': 'passed', 'other bench': 'skipped'}
    # every entry records the options of its own run
    assert all(e['options']['hot_runs'] == 5 and 'date' in e for e in manifest['entries'])
    assert [p.name for p in hiptensor_bench.result_files(out)] == ['perm__good.csv']
    assert len(perf_model.read_results(out / 'perm__good.csv')[1]) == 1

    # a second run into the same directory keeps the earlier entries
    good2 = tmp_path / 'good2.csv'
    good2.write_text(good.read_text())
    write_ctest(bench, [('perm2', str(good2))])
    assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir', str(out),
                                 '--gemm-baseline', 'none', '--hot-runs', '7']) == 0
    entries = hiptensor_bench.read_manifest(out)['entries']
    assert [e['options']['hot_runs'] for e in entries] == [5, 5, 7]
    assert sorted(p.name for p in hiptensor_bench.result_files(out)) == ['perm2__good2.csv',
                                                                         'perm__good.csv']
    write_ctest(bench, [('perm', str(good)), ('other', str(tmp_path / 'unsupported.yaml'))])

    # a missing client is recorded as not run, and the run goes on
    client.unlink()
    code = hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir', str(out),
                                 '--gemm-baseline', 'none'])
    assert code == 1
    statuses = {e['name']: e['status'] for e in hiptensor_bench.read_manifest(out)['entries']}
    assert statuses['perm bench'] == 'not run' and statuses['perm2 bench'] == 'passed'


FAKE_HANGING_CLIENT = r'''#!/usr/bin/env python3
import sys
args = sys.argv[1:]
if 'hang' in ' '.join(args):
    print('HW Exception by GPU node-2 (Agent handle: 0x1) reason :GPU Hang')
    sys.exit(134)
out = args[args.index('-o') + 1]
with open(out, 'a') as handle:
    handle.write(open(args[args.index('-y') + 1]).read())
'''


def test_run_stops_when_the_gpu_is_lost(tmp_path, capsys):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    client = tmp_path / 'bin' / 'fake_client'
    client.write_text(FAKE_HANGING_CLIENT)
    client.chmod(0o755)
    good = tmp_path / 'good.csv'
    good.write_text(PERMUTE_HEADER + '\n' + permute_row('[8 8] ', '[1 0] ', 0.01, 'reversed')
                    + '\n')
    write_ctest(bench, [('first', str(good)), ('second', str(tmp_path / 'hang.yaml')),
                        ('third', str(good)), ('fourth', str(good))])
    out = tmp_path / 'out'
    assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir', str(out),
                                 '--gemm-baseline', 'none']) == 1
    entries = hiptensor_bench.read_manifest(out)['entries']
    assert [e['status'] for e in entries] == ['passed', 'failed (GPU lost)', 'not run',
                                              'not run']
    assert entries[2]['reason'] == 'GPU lost in second bench'
    assert '2 remaining entries not run' in \
        capsys.readouterr().err


def test_default_run_leaves_out_the_sweeps(tmp_path, capsys):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    (bench / 'CTestTestfile.cmake').write_text(
        'add_test("client suite bench" "../../client" -y a.yaml)\n'
        'add_test("client sweep_a bench-sweep" "../../client" -y sweep_a.yaml)\n'
        'set_tests_properties("client suite bench" PROPERTIES LABELS "bench")\n'
        'set_tests_properties("client sweep_a bench-sweep" PROPERTIES LABELS "bench-sweep")\n')
    out = str(tmp_path / 'out')
    for extra, expected in (([], ['client suite bench']),
                            (['--label', 'bench-sweep'], ['client sweep_a bench-sweep']),
                            (['--label', 'all'], ['client suite bench',
                                                  'client sweep_a bench-sweep']),
                            (['--filter', 'sweep'], ['client sweep_a bench-sweep'])):
        assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir', out,
                                     '--dry-run'] + extra) == 0
        printed = capsys.readouterr().out
        names = [line.split('] ', 1)[1] for line in printed.splitlines()
                 if line.startswith('[')]
        assert names == expected, extra


def test_run_fails_when_the_gemm_baseline_fails(tmp_path, monkeypatch):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    client = tmp_path / 'bin' / 'fake_client'
    client.write_text(FAKE_CLIENT)
    client.chmod(0o755)
    config = tmp_path / 'contraction.csv'
    config.write_text(CONTRACTION_HEADER + '\n' + contraction_row(
        '[[64 64] [64 64] [64 64]]', '[[0 2] [1 2] [0 1] ]', 0.01, 'canonical') + '\n')
    write_ctest(bench, [('contraction', str(config))])
    monkeypatch.setattr(hiptensor_bench, 'find_tool', lambda name, directory=None: None)
    assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir',
                                 str(tmp_path / 'out')]) == 1


def test_custom_entries_of_one_client_with_two_configs(tmp_path, capsys):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    client = tmp_path / 'bin' / 'fake_client'
    client.write_text(FAKE_CLIENT)
    client.chmod(0o755)
    out = tmp_path / 'out'
    for stem in ('first', 'second'):
        config = tmp_path / f'{stem}.csv'
        config.write_text(PERMUTE_HEADER + '\n'
                          + permute_row('[8 8] ', '[1 0] ', 0.01, 'reversed') + '\n')
        assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--binary', 'fake_client',
                                     '--config', str(config), '--output-dir', str(out),
                                     '--gemm-baseline', 'none']) == 0
    names = [e['name'] for e in hiptensor_bench.read_manifest(out)['entries']]
    assert names == ['fake_client custom first', 'fake_client custom second']
    assert len(hiptensor_bench.result_files(out)) == 2


def test_dry_run_leaves_the_results(tmp_path, capsys):
    bench = tmp_path / 'bin' / 'hiptensor' / 'bench'
    bench.mkdir(parents=True)
    write_ctest(bench, [('perm', str(tmp_path / 'c.yaml')), ('red', str(tmp_path / 'd.yaml'))])
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'perm__c.csv').write_text('earlier results\n')
    assert hiptensor_bench.main(['run', '--bench-dir', str(bench), '--output-dir', str(out),
                                 '--dry-run']) == 0
    assert (out / 'perm__c.csv').read_text() == 'earlier results\n'
    assert not (out / hiptensor_bench.MANIFEST).exists()
    printed = capsys.readouterr().out
    assert '[1/2] perm bench' in printed and '[2/2] red bench' in printed


def test_per_xcd_clock_columns_end_to_end(tmp_path):
    header = PERMUTE_HEADER + ', avg-freq_0, avg-freq_1, median-freq_0, median-freq_1, ' \
                              'avg-MCLK, median-MCLK'
    row = permute_row('[8 8] ', '[1 0] ', 0.01, 'reversed') + ', 2000, 1500, 2000, 1500, 900, 900'
    path = tmp_path / 'p.csv'
    path.write_text(header + '\n' + row + '\n')
    _, rows = perf_model.read_results(path)
    assert perf_model.row_clocks(rows[0]) == (1500, 900)
    machine = perf_model.Machine(gbps=1000, mclk_max_mhz=1000)
    metrics = perf_model.result_metrics(perf_model.PERMUTE, rows[0], machine)
    assert metrics['ceiling'] == pytest.approx(900)


def test_report_with_a_single_result_and_zero_efficiency(tmp_path):
    out = tmp_path / 'one'
    out.mkdir()
    rows = [permute_row('[8 8] ', '[1 0] ', 0.01, 'reversed'),
            permute_row('[8 8] ', '[0 1] ', 0.01, 'identity').replace(', BENCH', ', BENCH')]
    # a result with 0 GB/s (too fast to measure) must not break the log scale
    rows[1] = rows[1].split(', ')
    rows[1][12] = '0'
    rows[1] = ', '.join(rows[1])
    (out / 'p.csv').write_text(PERMUTE_HEADER + '\n' + '\n'.join(rows) + '\n')
    assert hiptensor_plot.main(['report', str(out), '--gbps', '1000']) == 0
    assert (out / 'plots' / 'efficiency_permute.png').exists()
    table = (out / 'plots' / 'efficiency_permute.csv').read_text().splitlines()
    assert len(table) == 2  # the zero-bandwidth result is left out


def test_compare_per_clock(tmp_path):
    for name, ms, clock in (('a', 0.02, 1000), ('b', 0.02, 2000)):
        out = tmp_path / name
        out.mkdir()
        row = permute_row('[8 8] ', '[1 0] ', ms, 'reversed') + f', {clock}, {clock}, 900, 900'
        (out / 'p.csv').write_text(PERMUTE_HEADER + CLOCKS + '\n' + row + '\n')
    assert hiptensor_plot.main(['compare', str(tmp_path / 'a'), str(tmp_path / 'b'),
                                '--per-clock']) == 0
    table = (tmp_path / 'a' / 'compare_b' / 'speedup_permute.csv').read_text().splitlines()
    # same time, B at twice the clock: A does the work in half the cycles
    assert table[1].endswith(',2')
