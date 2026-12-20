# Conv checks: what to run, and how to read it

This page is for people who change a convolution kernel, its builder, its
dispatch or its tests. It says which command to run at each step, what the
output means, and how to find out what a change did inside a kernel. The test
strategy behind it (tiers, lanes, what CI runs) is in
[`TESTING.md`](../../TESTING.md); this page only points there.

Every command below runs from `rocke/library`, with this tree's packages on
the path:

```bash
cd dnn-providers/hip-kernel-provider/rocke/library
export PYTHONPATH=../platform/python:.
```

Run them under the CI-matched environment: the COMGR and LLVM of the
TheRock revision CI pins, made once by `python tools/setup_dev_env.py` from
`rocke/` ([`BUILDING.md`, "CI-matched environment"](../../BUILDING.md#ci-matched-environment-perf-parity-and-aot-work)).
The kernel health budgets are recorded for that compiler only. Every run of
`conv_check.py` prints the loaded compiler first and says whether it is that
build; under another compiler the per-instance budget check runs with the
strict rule (no spill, no scratch) and fails for the instances that carry an
allowance, and nothing it measures is what CI's compiler would produce.

## 1. Three run sizes

`tests/conv_check.py` runs the conv tests the CTest registration of this tree
selects, on every GPU of the machine (`HIP_VISIBLE_DEVICES` narrows it), and
ends with a verdict and a block to paste into the pull request.

| When | Command | What it runs |
|---|---|---|
| While editing | `python tests/conv_check.py smoke` | Host unit subset and one numeric case per family; a minute or less |
| Before a pull request | `python tests/conv_check.py gate --cache <cache folder>` | Every conv test of the quick, standard and comprehensive entries but the exhaustive cohort, including L1 (every catalog instance compiled, held to its budgets, and its scalar register allocation checked) and L3 (every catalog instance of the local GPU's arch launched and checked against the CPU reference); the kernel health diff against the base |
| Weekly, per platform | `python tests/conv_check.py full` | Everything, the exhaustive cohort included; compiles cold (no cache) |

Options worth knowing:

- `--changed [BASE]` runs only the test files the diff against BASE reaches
  through imports (default BASE: as `--base` resolves it). It also narrows L1
  and L3 to the catalog instances whose LLVM IR the change altered, so a
  change that touches no kernel runs none of them and says so. A changed
  file it cannot map to tests (a data file, a conftest, a deleted module)
  makes it run the whole size, and it says which.
- `--base BASE` is what the change is measured against (`--changed`, the
  kernel health diff). Default: the merge-base with the target branch of
  the branch's open pull request (read with `gh`), else with its upstream
  when that is not the branch's own pushed copy. After `git push -u` the
  upstream is that copy, and a branch compared with its own copy shows only
  what is not pushed yet, so with no pull request the run stops and asks
  for the base: `--base origin/<target branch>`. The run prints the base and
  how it was chosen, and so does the attestation.
- `--cache DIR` keeps compiled code objects in `DIR` between runs
  (`ROCKE_HSACO_CACHE`); the summary counts its hits and misses. Use one
  folder per machine. A second `gate` on an unchanged tree compiles almost
  nothing.
- `--forecast --install <prefix> [--base-install <prefix of the base>]`
  runs `tools/ci_forecast.py` against a provider install of this tree while
  the tests run: the pre-commit hooks and the CI time check, each finding
  classed as introduced by the change or already on the base. A finding the
  change introduces makes the verdict RED. The install is the one
  `cmake --install` writes (see [`BUILDING.md`](../../BUILDING.md)).
- `--no-health-diff` skips the kernel health diff; `--list` prints the plan
  and runs nothing; `--out DIR` names the run folder, new or empty
  (default: a new temporary one); `--devices 0,1` picks GPUs.

A complete pre-PR run, from a clean work tree:

```bash
python tests/conv_check.py gate --cache <cache folder> --forecast --install <prefix> --base-install <prefix of the base>
```

## 2. Reading the attestation

The run folder holds the logs of every process, the run records,
`summary.json` (everything, machine-readable), `health/diff.md` and
`health/diff.json`, and `attestation.md`, the block that goes into the pull
request description, one per platform the change targets:

```text
#### conv_check `gate`: RED

- commit: `<sha>` on `<branch>`
- platform: gfx950 x4; host Linux x86_64; compiler LLVM 24.0.0 (22f991168c27), the build the health budgets are blessed for
- selection: gate: registered conv entries
- base: `02105dd74eaf`, the merge-base with origin/<target branch>, this branch's pull request target
- tests: 11190 passed, 0 failed, 2188 skipped, 42 deselected; wall 141 s
- unexpected skips (3):
  - 3 x skip stride > 1 is not supported (got 2)
- catalog instances launched individually by a passing test: gfx950 dgrad 406/406, fwd 466/466, wgrad 468/468
- kernel health diff (static, against `02105dd74eaf`): the change touched the IR of no catalog instance
- compile cache: 11891 hits, 0 misses of 11891 requests
- CI forecast (base-install): 2 finding(s) introduced, 11 already on the base; exit status 1
  - introduced: shard_over_limit:linux:standard:1
  - introduced: grown_entry:linux:rocke_pytest_runtime_tools
- not proven on this machine:
  - 1132 tests skipped as another arch, e.g. ...
```

That run is RED twice over: three skips declare no lane, and the forecast
found two CI findings the branch introduces (`logs/forecast.log` in the run
folder has the fix commands for each). A change to a kernel adds the health
findings under the health line, for example:

```text
- kernel health diff (static, against `<base>`): the change touched the IR of 48 catalog instance(s)
  - **regression: occupancy down 10**
  - change: LDS bytes up 22, registers down 12, registers up 10, barriers/waits changed 8
  - context: code changed 48
```

- **Verdict.** RED: a test failed or errored, a test process died, a skip was
  unexpected (`--allow-unexpected-skips` relaxes that one), the forecast
  found a finding the change introduces, or the forecast was asked for and
  could not run (the line says why; an install that is not of this work
  tree is refused: build and install the provider again). GREEN with
  warnings: a file of the selection proved nothing (no test selected, or
  all skipped). GREEN otherwise.
- **platform.** The GPUs by device identifier and the compiler; a run under a
  compiler the budgets are not blessed for says so here and under "not
  proven".
- **Skips.** Each skip is classed by the lane its reason declares
  (`rocke.tests.lanes`). Another arch, missing hardware, a build variant this
  machine lacks and scheduled work are expected and listed under "not
  proven"; any other skip is unexpected and fails the run.
- **launched individually.** Per direction of the local arch, how many of the
  catalog instances a passing test launched by themselves (read from the
  kernel records of the run, `records/conv_kernels/`). After a `gate` or
  `full` on a gfx950 machine every shipped gfx950 kernel reads N/N.
- **kernel health diff.** How many catalog instances the change altered, and
  the named findings with their counts, regressions in bold. Static
  quantities only (registers, spills, scratch, LDS bytes, occupancy,
  instruction counts), never a timing. It does not change the verdict: a
  spill beyond an instance's allowance fails L1 on its own. The full table
  is `health/diff.md`; paste it under the attestation when it names a
  regression.
- **not proven on this machine.** What this run could not show: other
  arches, build variants, native programs, exhaustive tests left out. Another
  platform's attestation covers some of it; CI covers gfx942 standard only.

## 3. My change touched a kernel: what changed inside it

Go down this list and stop when you know enough. Each step costs more than
the one before. Everything measured stays in the output folder; a pull
request gets ratios and named findings only, never absolute times, cycle
counts or counter values.

**1. Static health diff (host, seconds to minutes).** `gate` already ran it;
by hand (`<target branch>` is the branch your pull request merges into, not
your branch's own pushed copy):

```bash
python -m benchmarks.common.conv_health diff --base "$(git merge-base HEAD origin/<target branch>)" --changed-only
```

It hashes the IR of all catalog instances at both revisions, compiles the
ones that differ, and names what changed per instance: `new spill`, `spills
grew`, `scratch grew`, `occupancy down` (regressions), `LDS bytes up`,
`registers down`, `MFMA count changed`, `LDS round-trips changed`,
`barriers/waits changed` (changes), `code changed` and `IR changed, code
identical` (context). `conv_health changed --base REF` prints only the ids;
`conv_health collect --filter <id> -o report.json` gives one instance's full
static report.

`conv_health alloc-check` asks a different static question: did the loaded
compiler allocate the kernel's spilled scalar registers consistently (every
lane reloaded from a spill slot was stored to it on every path)? It compiles
each kernel of each instance's launch plan once more with an allocator dump
and needs no GPU, so it covers the arches this machine cannot launch. It is
trusted only on compiler builds it has been validated on (recorded beside the
health budgets); on any other build it says so and checks nothing.

**2. Counters and phases (GPU of the instance's arch, minutes).** For one
instance the diff named, both revisions in one session:

```bash
python -m benchmarks.common.conv_health.measured counters --instance gfx950/fwd/implicit_gemm/fp16/e7ebc978a7 --base "$(git merge-base HEAD origin/<target branch>)" -o <output folder>
python -m benchmarks.common.conv_health.measured phases --instance gfx950/fwd/implicit_gemm/fp16/e7ebc978a7 -o <output folder>
```

`counters` reads hardware counters (`rocprofv3 --pmc`) over repeats: LDS bank
conflict rate, cache hit rates, busy and wait fractions, matrix share; each
diagnostic is `changed` only beyond three times its spread. `phases` traces
one dispatch (`rocprofv3 --att`) and splits its cycles and stalls into load,
local memory, compute and store, with the top stall sites mapped to the
Python that emitted them. `measured diff BASE_OUT HEAD_OUT` names what
changed between two such folders, as ratios and shares.

**3. Block kernels (GPU, minutes).** When a shared helper changed (the
tile loader, the LDS hand-off, the MFMA loop, the epilogue), measure the
helper alone against its ceiling, base and head:

```bash
python -m benchmarks.common.conv_blocks run --base "$(git merge-base HEAD origin/<target branch>)" -o <output folder>
```

Each block prints its ratio to its ceiling (1.0 is at the ceiling) for both
revisions. What a block isolates and why its ceiling is the right one:
[`benchmarks/common/conv_blocks/README.md`](../benchmarks/common/conv_blocks/README.md).

**4. Whole-kernel A/B (GPU, minutes).** Parts do not add up, so confirm on
the real kernel:

```bash
python -m benchmarks.common.conv_blocks ab --instance gfx950/fwd/implicit_gemm/fp16/e7ebc978a7 --base "$(git merge-base HEAD origin/<target branch>)" -o <output folder>
```

It builds the instance at both revisions, checks both and a control arm
against the CPU reference before and after timing, runs them in alternating
rounds in one process, and prints head/base with its interval, the control's
noise band and a verdict (`faster`, `slower`, `within noise`, `too noisy`). The ratio may
go into the pull request.

## 4. Coverage

`tests/conv_coverage.py` prints which tests give which evidence for each
shipped conv kernel (L0 host logic to L4 exhaustive), in which entry and
tier, and whether a CI job runs it:

```bash
python tests/conv_coverage.py report --arch gfx950          # the map
python tests/conv_coverage.py holes                         # what is missing, worst first
python tests/conv_coverage.py which kernels/common/conv_implicit_gemm.py
python tests/conv_coverage.py which direct_nongrouped       # by family
python tests/conv_coverage.py evidence --records <run folder>
python tests/conv_coverage.py check                         # the ratchet test_conv_coverage.py runs
```

`evidence` reads a `conv_check.py` run folder (or any `ROCKE_RUN_RECORDS_DIR`)
and folds what the run actually built and launched into the map: per catalog,
the instances launched individually, and every place where a run disagrees
with the declarations (a file that declares numeric evidence on this arch
but launched nothing, or launched a family it does not declare).

## 5. Adding a conv test

1. **Tier.** A new test goes to the standard tier only when it is a cheap host
   unit test (well under a second in all); anything else goes to the
   comprehensive tier, because the standard tier's time budget is spent.
   Put it in an existing entry of `tests/ctest_lists.cmake`; a file only a
   comprehensive entry runs needs a record in
   `platform/python/rocke/tests/pending_lanes.py` (see the conv records
   there). The rules: [`TESTING.md` §5.0.3](../../TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test).
2. **Skips.** A case the machine cannot run skips through
   `rocke.tests.lanes` (`skip_needing_arch`, `skip_until`), so the runner
   can class it; a bare `pytest.skip` reads as unexpected.
3. **Coverage.** Add one line to `tests/conv_coverage_declarations.py` saying
   what the file covers (level, directions, families, arches, oracle), then
   run `python tests/conv_coverage.py check`.
4. **Forecast.** A test that joins a standard entry grows its test count;
   before pushing, build and install the provider and run
   `python ../tools/ci_forecast.py --install <prefix>`. An entry that
   outgrew its recorded count is fixed with `--fix scale` (an estimate) or
   `--fix local-run`; the bookkeeping goes in its own last commit.
5. **Run `gate`** (with `--changed` while iterating) and paste the
   attestation.
