# Testing

Kintsugi has a utility suite in `utilities/kintsugi/tests` and a planner suite in
`tensilelite/tensilelite/Kintsugi/tests`. Both run on the CPU, and no test needs a GPU. A runner
script groups the tests by cost, enforces a time limit for each suite, and checks coverage on
request.

## Running the tests

Run the utility suite from `projects/hipblaslt/utilities` with `../tensilelite` on `PYTHONPATH`
or with [both packages installed](getting-started.md#installation).

```sh
cd projects/hipblaslt/utilities
PYTHONPATH="$PWD/../tensilelite${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest -q kintsugi/tests
```

The assignment preserves existing `PYTHONPATH` entries, such as the path to a local `rocisa`
build.

Run the planner suite from `projects/hipblaslt/tensilelite`.

```sh
cd projects/hipblaslt/tensilelite
python3 -m pytest -q tensilelite/Kintsugi/tests
```

Do not run the utility suite from the `kintsugi` directory, where the local `queue.py` shadows
Python's standard `queue` module. pytest still uses `kintsugi` as its root directory, so the
node ID of a utility test starts with `tests/`. Include that prefix when you deselect a test by
node ID.

If a prerequisite other than Python is missing, pytest skips the tests that need it, so report
the skip count with the result.

## Prerequisites and markers

In addition to TensileLite's Python dependencies, the generator tests need a build of `rocisa`
and the ROCm compiler. The zero-shot tests also need NumPy and SciPy. In both suites, a test
that needs more than Python carries a marker.

| Marker | Prerequisite |
| --- | --- |
| `generator` | TensileLite generator with a build of `rocisa` |
| `origami` | `origami-score`, Origami's command-line edit scorer |
| `rocm_origami` | `origami` Python package (rocm-origami) that has `hardware_t.get_simds_per_cu` |
| `browser` | Chromium and Playwright, with the browser selected by `KINTSUGI_CHROMIUM` |
| `docs` | Sphinx for building the generated reference |
| `shipped_logic` | Logic tree shipped with the checkout |
| `gpu` | GPU |

The planner uses the `origami` package for its automatic split. No Kintsugi test carries the
`gpu` marker.

The runner uses `slow`, `timing`, and `resource` to group tests by cost.

| Marker | Meaning |
| --- | --- |
| `slow` | The case takes at least 30 seconds on the reference CPU. For a parametrized test, the marker can apply to all cases. |
| `timing` | The test runs serially without tracing because it checks a wall-clock limit. |
| `resource` | The test checks a memory or process limit, and tracing would disturb the measurement. |

Run this command from `projects/hipblaslt/utilities` to select the tests that need only Python
and a checkout.

```sh
PYTHONPATH="$PWD/../tensilelite${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest -q kintsugi/tests \
  -m "not generator and not origami and not rocm_origami and not browser and not docs"
```

Without a build of `rocisa`, pytest still collects both suites but counts each test module that
imports the generator as one skipped test.

When the generator and `origami-score` are available, pytest also runs the tests that start the
second interpreter of MCP mode `gpu`. Python 3.11 is the first version to accept `-P`, so these
tests fail on earlier versions.

## Test runner

From `projects/hipblaslt`, use [`scripts/run-tests.sh`](../scripts/run-tests.sh) to run both
suites. The runner uses [`scripts/test-env.sh`](../scripts/test-env.sh) to add both trees to
`PYTHONPATH` and hide all GPUs from the runtimes. For each suite, the runner prints the result,
each failure, and the reasons for the skipped tests. Pass `tensilelite` or `utility` to run one
suite.

```sh
utilities/kintsugi/scripts/run-tests.sh --fast
utilities/kintsugi/scripts/run-tests.sh tensilelite -- -k parity
utilities/kintsugi/scripts/run-tests.sh --coverage
```

With no suite specified, `--fast` runs the fast tests in both suites. The `tensilelite` example
limits the run to planner tests that match `parity`, while `--coverage` alone runs the full
coverage check.

By default, the runner divides the tests into three groups and executes each test once. The
`timing` and `resource` tests run first, serially and without tracing. The runner then executes
the `slow` tests and finishes with the fast group, which contains all remaining tests.

Use `--timing`, `--slow`, or `--fast` to select one group. When you pass a pytest selection
after `--` with no group flag and no `--coverage`, the runner executes it once. With a group
flag, a test must match both the group and any pytest `-m` expression that you supply.

If `rocisa` is not installed, set `KINTSUGI_ROCISA` to the directory that contains the built
package, and `test-env.sh` adds that directory to `PYTHONPATH`. The script reads the path to the
`origami-score` executable from `KINTSUGI_SCORER`. It also reads `KINTSUGI_CHROMIUM`, which you
can set to the path to a Chromium executable or to `1` for Playwright's copy.

### Workers and time limits

Install the utility's `test` extra for pytest-cov and parallel workers. With pytest-xdist, the
runner uses up to eight workers within the CPU allocation. Set `KINTSUGI_TEST_WORKERS` to
override that count, or to `1` for a serial run.

The runner schedules slow utility tests individually, with or without coverage, so that library
builds run in parallel. Without coverage, it schedules fast utility tests individually as well.
Under coverage, it assigns the fast utility tests from each file to one worker so that they can
share expensive module fixtures. The runner always assigns planner tests to workers by file.

All groups in a suite share one timeout, which you set in seconds with `KINTSUGI_TEST_TIMEOUT`.
For a focused pytest selection or `--timing`, the default timeout is 1,800 seconds. To allow
time for real library builds, the default for other runs is 7,200 seconds without coverage and
21,600 seconds with coverage.

## Treating skips as failures

Even after you exclude the tests that the machine cannot run, pytest can skip a selected test if
an expected prerequisite is missing. The run can still pass if that test skips or if your filter
excludes an entire group of tests.

With `KINTSUGI_TEST_NO_SKIP=1`, a selected test fails if it skips because a prerequisite from
the [first marker table](#prerequisites-and-markers) is missing. Skips for other reasons do not
fail the run. On a host with every prerequisite, including user and mount namespaces, set
`KINTSUGI_TEST_NO_SKIP` to `all` to fail the run on any skip.

Set `KINTSUGI_TEST_REQUIRE` to a comma-separated list of markers, as in
`KINTSUGI_TEST_REQUIRE=generator,shipped_logic`. The run stops with an error if any listed
marker is missing from the selected tests.

## Coverage

With `--coverage`, the runner measures Python coverage in both trees. It includes the launcher
and the code executed in subprocesses but excludes the tests themselves. Each run starts with an
empty coverage database. The full check uses unrounded values and requires coverage above 95%
for executable lines and above 95% for branch exits.

`--coverage` enables `KINTSUGI_TEST_NO_SKIP` by default, so a full run needs the
[prerequisites](#prerequisites-and-markers) for every marker used in either suite. A full
coverage run also requires Python 3.11 or later because it includes the tests that start the
second interpreter of MCP mode `gpu`.

Under coverage, the timing and resource tests still run outside the profiler, and their limits
do not change. For a partial report, select one suite with `--coverage`, or one group with
`--fast --coverage` or `--slow --coverage`. Your selection must include at least one test from
each requested group, even after pytest applies your filters. Set `KINTSUGI_COVERAGE_JSON` to
save the report to a file. Set `KINTSUGI_COVERAGE_XML` to save it as Cobertura XML, the format
that Codecov reads.

The runner also writes the report when tests fail, because the tests still ran to the end. It
writes no report after a timeout or when the coverage data is incomplete.

## Marker assignment

Tests declare `slow`, `timing`, and `resource` directly, and they can declare their
prerequisites the same way. For each skip that a test can reach,
[`prerequisites.py`](../../../tensilelite/tensilelite/Kintsugi/tests/prerequisites.py) also
assigns the corresponding prerequisite marker to the test. It checks the test's `skip` and
`skipif` marks and looks for skips at the top of the test module. It also scans the source of
the test and its fixtures. If the test or a fixture calls a function in the test directory by
name, the scan includes that function's source.

Tables in the `conftest.py` files handle the cases that the scan misses. `UNGATED` lists tests
that use a prerequisite but do not skip when it is missing. For parametrized tests, `SPARED`
lists cases that need fewer prerequisites than the others.

If an entire module skips, pytest collects one test named `import` with the module's markers.
Generator modules skip this way when `rocisa` is missing. If `rocisa` is installed but Python
cannot import it, pytest reports an error instead of a skip.

## Runtime tests of the overlay

The C++ suites `TuningStore` and `OverlayTuningStore` test how the hipBLASLt runtime applies an
overlay. Client builds compile both suites into `hipblaslt-test`. If you configure hipBLASLt
without clients, set `-DHIPBLASLT_BUILD_TUNING_STORE_TESTS=ON` to build the suites on their own
without a device.

## Continuous integration

The [Component CI lane](../../../../../.github/workflows/component-ci-kintsugi.yml) for Kintsugi
is the only lane that runs the two suites and the only place where their coverage is measured.
The lane starts for a change to either Kintsugi tree or to the rocisa package. It also starts
for a change to the Python sources of TensileLite's generator outside `Tests`, or to the headers
and sources of TensileLite's host library (`tensilelite/include/Tensile` and `tensilelite/src`).
A change to Origami or to its Python package starts it too, as does a change to a client or
library source that Kintsugi parses. `SOURCES` in `advisor/zeroshot/conditions.py` and
`advisor/zeroshot/mx.py` name those sources.

One job runs the Python-only tests, while the generator jobs build `rocisa` and `origami-score`
and install the remaining prerequisites. An ordinary run has separate fast and slow jobs, and
the fast job checks the timing and memory limits first. A third job, named `codecov`, measures
the coverage of the fast tests in both suites and uploads the report to Codecov. Codecov shows
the result on a pull request under the `Kintsugi` flag. A manual Component CI run replaces
these three jobs with one job that checks coverage for both suites.

A generator job needs `origami-score` and an `origami` package that has
`hardware_t.get_simds_per_cu`. If either prerequisite is missing, the job runs the tests that do
not need it and then fails. In that case, a manual run replaces the coverage check with the
timing, fast, and slow steps.

The lane sets `KINTSUGI_TEST_NO_SKIP=1` and lists the required markers for each run in
`KINTSUGI_TEST_REQUIRE`. The runner must select at least one test for each listed marker. When
`origami-score` is available, the fast and slow utility runs must each select a test marked
`origami`. The fast planner run must select a test marked `rocm_origami` if the `origami`
package provides `hardware_t.get_simds_per_cu`.

## Zero-shot jobs in real processes

[`tests/parallel_harness.py`](../tests/parallel_harness.py) runs a zero-shot job in real spawned
processes with a stub generator. The stub is an `Oracle` whose derivations follow fixed rules,
and it can derive in helper processes. The tests vary worker and helper counts and inject
failures. When the module compares
two runs, it ignores only times, solution UIDs, and hashes computed from those values.

## Related pages

- [Python versions and packages that the tests need](getting-started.md)
- [Runbook commands that the documentation tests run as written](zero-shot/runbook.md)
- [Building the generated reference that the documentation tests check](api-reference.md)
- [Planner overview](planner/overview.md)
