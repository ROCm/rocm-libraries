# Conv checks: what to run, and how to read it

This page is for people who change a convolution kernel, its builder, its
dispatch or its tests. It says which command to run at each step, what the
output means, and how to find out what a change did inside a kernel. The test
strategy behind it (tiers, lanes, what CI runs) is in
[`TESTING.md`](../../TESTING.md); this page only points there.

## 0. Environment

Run everything under the CI-matched environment: the COMGR and LLVM of the
TheRock revision CI pins
([`BUILDING.md`, "CI-matched environment"](../../BUILDING.md#ci-matched-environment-perf-parity-and-aot-work)).
In a new shell, from the root of the checkout:

```bash
cd dnn-providers/hip-kernel-provider/rocke
VENV=$(python3 tools/setup_dev_env.py)   # the first time minutes, then seconds
. "$VENV/bin/activate"
cd library
export PYTHONPATH=../platform/python:.   # this tree's packages first
```

Every command below runs from `rocke/library` in that shell.

- **The compiler.** The kernel health budgets are recorded for that
  compiler only. Every run of `conv_check.py` prints the loaded compiler
  first and says whether it is that build; under another compiler the
  per-instance budget check runs with the strict rule (no spill, no
  scratch) and fails for the instances that carry an allowance, and nothing
  it measures is what CI's compiler would produce.
- **The LLVM tools.** The venv puts no `llvm-objdump`, `llvm-readelf` or
  `llc` on PATH; its ROCm has them beside its COMGR. `conv_check.py` and
  `conv_health` look for them there (then in `$ROCM_PATH` and `/opt/rocm`)
  and use them, saying so in the preflight (`tools: ... found in ...`).
  Found nowhere, `conv_check.py` still runs, but its verdict line says the
  per-instance static checks did NOT run (GREEN with warnings at best) and
  gives the fix, and a `conv_health` command that compiles stops with the
  fix: put your ROCm's `lib/llvm/bin` on PATH.
- **`gh`.** The runner asks `gh pr view` for the target branch of the
  branch's pull request, the base it measures the change against. Without
  `gh` (or before the pull request exists), name the base with `--base`.
- **GPUs.** Every GPU of the machine is used; `HIP_VISIBLE_DEVICES=0,1`
  (or `--devices 0,1`) narrows it.

## 1. Three run sizes

`tests/conv_check.py` runs the conv tests the CTest registration of this tree
selects, on every GPU of the machine (`HIP_VISIBLE_DEVICES` narrows it), and
ends with a verdict and a block to paste into the pull request.

| When | Command | What it runs |
|---|---|---|
| While editing | `python tests/conv_check.py smoke` | Host unit subset and one numeric case per family; about 15 s on 4 gfx950 |
| Before a pull request | `python tests/conv_check.py gate --cache ~/.cache/rocke-conv-check --base origin/users/barkocot/rocke-conv-engines-staging` | Every conv test of the quick, standard and comprehensive entries but the exhaustive cohort, including L1 (every catalog instance compiled, held to its budgets, and its scalar register allocation checked) and L3 (every catalog instance of the local GPU's arch launched and checked against the CPU reference); the kernel health diff against the base. On 4 gfx950: 4.5 to 5 minutes with an empty cache, about 2.5 once it is warm; `--changed` after a kernel edit about 2 |
| Weekly, per platform | `python tests/conv_check.py full` | Everything, the exhaustive cohort included; compiles cold (no cache) |

The cache folder is any folder outside the repository; one per machine,
kept between runs (`~/.cache/rocke-conv-check` is a good default). The base
is the branch your pull request merges into (`origin/<target branch>`; the
staging branch above is the conv team's). With an open pull request and
`gh`, `--base` may be left out.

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
  for the base: `--base origin/<target branch>`. A default that comes out as
  HEAD itself (an upstream at the same commit) would compare the tree with
  itself, so the run stops and asks too. The run prints the base and how it
  was chosen, and so does the attestation.
- `--cache DIR` keeps compiled code objects in `DIR` between runs
  (`ROCKE_HSACO_CACHE`); the summary counts its hits and misses. Use one
  folder per machine. A second `gate` on an unchanged tree compiles almost
  nothing.
- `--forecast --install <install> [--base-install <install of the base>]`
  runs `tools/ci_forecast.py` against a provider install of this tree while
  the tests run: the pre-commit hooks and the CI time check, each finding
  classed as introduced by the change or already on the base. A finding the
  change introduces makes the verdict RED. How to make the install: below.
- `--no-health-diff` skips the kernel health diff; `--list` prints the plan
  and runs nothing; `--out DIR` names the run folder, new or empty
  (default: a new temporary one); `--devices 0,1` picks GPUs.

**A provider install for the forecast.** On a machine with ROCm installed,
in the shell of section 0 (anywhere in the checkout). Replace `<rocm>` by
the ROCm prefix (e.g. `/opt/rocm`), `<build>` and `<install>` by folders
outside the repository (e.g. `~/rocke-build/my-change` and
`~/rocke-install/my-change`), and `<jobs>` by the parallel jobs (e.g. 96 on
a 384-core machine):

```bash
ROCM=<rocm>
cmake -S "$(git rev-parse --show-toplevel)" -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=$ROCM/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DROCM_PATH=$ROCM -DCMAKE_PREFIX_PATH=$ROCM \
  -DROCM_LIBS_ENABLE_COMPONENTS="hipdnn;hip-kernel-provider" \
  -DHIPKERNELPROVIDER_ENABLE_ROCKE=ON -DHIPKERNELPROVIDER_ENABLE_TESTS=ON \
  -DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF -DENABLE_ASM_SDPA_ENGINE=OFF -DHIPDNN_ENABLE_SDPA=OFF \
  -DENABLE_CLANG_TIDY=OFF -DENABLE_CLANG_FORMAT=OFF \
  -DPython3_EXECUTABLE="$VENV/bin/python" -DPython_EXECUTABLE="$VENV/bin/python"
cmake --build <build> -j <jobs>
cmake --install <build> --prefix <install>
```

What keeps it small: only hipDNN and the kernel provider are built
(`ROCM_LIBS_ENABLE_COMPONENTS`), without the kernel ingestor, the SDPA
engines, clang-tidy and clang-format. The Python is the venv's, so the
installed tests run with what the venv has. On a 384-core machine with
`-j 96` the first configure, build and install take about 1.5 minutes
(configure 15 s, build 80 s, install 1 s; the build folder takes about
1.2 GB, the install 0.5 GB); on fewer cores the build takes longer. Make the
install again after every commit and every edit of a Python file (the last
two commands; after a commit that changes a test, a few seconds): the
forecast compares the install with the work tree and refuses one that is
stale, naming the file that differs. For `--base-install`, make an install
of the base the same way from a checkout of it (`git worktree add
~/rocke-base <base>`, then `-S ~/rocke-base` and its own `<build>` and
`<install>`, e.g. `~/rocke-install/base`); without it, the forecast judges
the base approximately and says so.

A complete pre-PR run, from a clean work tree:

```bash
python tests/conv_check.py gate --cache ~/.cache/rocke-conv-check \
  --base origin/users/barkocot/rocke-conv-engines-staging \
  --forecast --install ~/rocke-install/my-change --base-install ~/rocke-install/base
```

It takes as long as `gate` alone (the forecast, about a minute, runs beside
the tests): about 2.5 minutes on 4 gfx950 with a warm cache.

## 2. Reading the attestation

The run folder holds the logs of every process, the run records,
`summary.json` (everything, machine-readable), `health/diff.md` and
`health/diff.json`, and `attestation.md`, the block that goes into the pull
request description, one per platform the change targets:

```text
#### conv_check `gate`: RED

- commit: `46838e2b329a31b8ab12b81fceeee67b23ae76ea` on `users/aledudek/rocke-conv-checks-polish`
- platform: gfx950 x4; host Linux x86_64; compiler LLVM 24.0.0 (22f991168c27), the build the health budgets are blessed for
- selection: gate: registered conv entries
- base: `02105dd74eaf`, origin/users/barkocot/rocke-conv-engines-staging, as named
- tests: 14507 passed, 0 failed, 2188 skipped, 42 deselected; wall 143 s
- unexpected skips (3):
  - 3 x skip stride > 1 is not supported (got 2), e.g. `library/tests/test_direct_conv_correctness.py::TestDirectConvBf16Correctness::test_bf16_cpg16`
  - RED for skips: a skip whose reason names no lane (`rocke.tests.lanes`) may hide a test that no longer runs anywhere. Either make the test name its lane (`skip_needing_arch`, `skip_until`), or, when the skip is known and owned elsewhere, run with `--allow-unexpected-skips` and say why in the pull request
- catalog instances launched individually by a passing test: gfx950 dgrad 406/406, fwd 466/466, wgrad 468/468
- kernel health diff (static, against `02105dd74eaf`): the change touched the IR of no catalog instance
- compile cache: 12344 hits, 0 misses of 12344 requests
- CI forecast (base-install): 1 finding(s) introduced, 12 already on the base; exit status 1
  - introduced: grown_entry:linux:rocke_pytest_runtime_tools
- not proven on this machine:
  - 11 native conv programs (not pytest; run them with `ctest -R conv` in a provider build): rocke_conv_direct_dgrad_pp_mfma_host, rocke_conv_direct_dw_dgrad_host, rocke_conv_direct_fwd_flex_mfma_host, rocke_conv_direct_fwd_pp_mfma_host, rocke_conv_direct_fwd_rr_mfma_host, rocke_conv_direct_fwd_tap1d_mfma_host, rocke_conv_direct_nchw_host, rocke_conv_direct_pp_mfma_host, rocke_conv_direct_wgrad_refusals_host, rocke_conv_implicit_gemm_dgrad_spec_guards, rocke_conv_implicit_gemm_spec_guards
  - library/tests/test_conv_pinned_reference.py: no registered entry selects it in this configuration
  - 42 exhaustive tests the selected entries deselect (run `conv_check.py full`)
  - 1132 tests skipped as another arch, e.g. "gfx942/fwd/implicit_gemm/bf16/33b9325508 needs one of ['gfx942']; found gfx950" and 1110 other reasons
  - 191 tests skipped as build-variant, e.g. "waits for build-variant: could not import 'rocke_library_engine': No module named 'rocke_library_engine'" and 9 other reasons
  - 860 tests skipped as runner-hardware, e.g. 'waits for runner-hardware: needs a gfx1250 GPU' and 747 other reasons
  - 2 tests skipped as ticket, e.g. "waits for ticket: could not import 'torch': No module named 'torch'"
  - 4 files whose every selected test needs another GPU arch (listed in summary.json)
  - C++ engine Python modules not importable: byte-identity and differential cases
```

That run (the complete pre-PR run above, on a warm cache, 143 s) is RED
twice over: the three stride-2 skips every `gate` shows today (see
"Unexpected skips" below), and one CI finding the branch introduces: it
added a test to `rocke_pytest_runtime_tools`, a standard entry, whose
recorded test count must be raised in a bookkeeping commit
(`logs/forecast.log` in the run folder has the fix commands). A change to a
kernel adds the health findings under the health line, for example:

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
  all skipped), a conv test file is selected by no entry (see section 5), or
  the LLVM tools were found nowhere, so the per-instance static checks did
  NOT run (the verdict line says so, and the attestation gives the fix).
  GREEN otherwise.
- **Unexpected skips.** A skip whose reason names no lane fails the run: it
  may hide a test that no longer runs anywhere. The attestation shows one
  example test per reason and the two ways out: make the test name its lane
  (`rocke.tests.lanes`), or, when the skip is known and owned elsewhere, run
  with `--allow-unexpected-skips` and say why in the pull request. Today
  every `gate` shows three of them, `skip stride > 1 is not supported (got
  2)`, in `test_cpg4`, `test_cpg16` and `test_bf16_cpg16` of
  `test_direct_conv_correctness.py`: one stride-2 shape of those tests is
  refused by the direct grouped kernel's validator, and the test skips it
  without a lane. It is not your change; it is with that test's owner. Until
  it is fixed, a `gate` reads RED for it alone, and
  `--allow-unexpected-skips` (said in the pull request) is the way through.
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

**1. Static health diff (host, seconds to minutes).** `gate` already ran it
into `health/diff.md` of its run folder; by hand (the base as in section 1,
the branch your pull request merges into), with the compile cache of your
`gate` runs, so that what they compiled is not compiled again (hashing the
IR of every instance, most of its 15 s or so, is not cached):

```bash
BASE=$(git merge-base HEAD origin/users/barkocot/rocke-conv-engines-staging)
ROCKE_HSACO_CACHE=~/.cache/rocke-conv-check python -m benchmarks.common.conv_health diff --base "$BASE" --changed-only
```

It hashes the IR of all catalog instances at both revisions, compiles the
ones that differ, and names what changed per instance: `new spill`, `spills
grew`, `scratch grew`, `occupancy down` (regressions), `LDS bytes up`,
`registers down`, `MFMA count changed`, `LDS round-trips changed`,
`barriers/waits changed` (changes), `code changed` and `IR changed, code
identical` (context). `conv_health changed --base "$BASE"` prints only the
ids; `conv_health collect --filter "$INSTANCE" -o ~/rocke-runs/report.json` gives the
full static report of one instance (chosen as below).

`conv_health alloc-check` asks a different static question: did the loaded
compiler allocate the kernel's spilled scalar registers consistently (every
lane reloaded from a spill slot was stored to it on every path)? It compiles
each kernel of each instance's launch plan once more with an allocator dump
and needs no GPU, so it covers the arches this machine cannot launch. It is
trusted only on compiler builds it has been validated on (recorded beside the
health budgets); on any other build it says so and checks nothing.

**Which instance to look at.** The steps below take one instance id, such
as `gfx950/fwd/implicit_gemm/fp16/e7ebc978a7`: take one from the findings
of the health diff (`health/diff.md` names the instances of each finding,
regressions first), or, when the diff names none you care about, from
`python -m benchmarks.common.conv_health changed --base "$BASE"`, the ids
whose IR the change touched. Its arch must be the local GPU's for steps 2
to 4:

```bash
INSTANCE=gfx950/fwd/implicit_gemm/fp16/e7ebc978a7   # an id the diff named
mkdir -p ~/rocke-runs
```

Each of steps 2 to 4 writes into a new folder of your choice outside the
repository; `~/rocke-runs/...` below is a suggestion.

**2. Counters and phases (GPU of the instance's arch, minutes).** For one
instance the diff named, both revisions in one session:

```bash
python -m benchmarks.common.conv_health.measured counters --instance "$INSTANCE" --base "$BASE" -o ~/rocke-runs/counters
python -m benchmarks.common.conv_health.measured phases --instance "$INSTANCE" -o ~/rocke-runs/phases
```

`counters` reads hardware counters (`rocprofv3 --pmc`) over repeats: LDS bank
conflict rate, cache hit rates, busy and wait fractions, matrix share; each
diagnostic is `changed` only beyond three times its spread; the report prints
the scale of its bank-conflict band (none, low, notable). `phases` traces
one dispatch (`rocprofv3 --att`) and splits its cycles and stalls into load,
local memory, compute and store, with the top stall sites mapped to the
Python that emitted them. `measured diff BASE_OUT HEAD_OUT` names what
changed between two such folders, as ratios and shares.

**3. Block kernels (GPU, minutes).** When a shared helper changed (the
tile loader, the LDS hand-off, the MFMA loop, the epilogue), measure the
helper alone against its ceiling, base and head:

```bash
python -m benchmarks.common.conv_blocks run --base "$BASE" -o ~/rocke-runs/blocks
```

Each block prints its ratio to its ceiling (1.0 is at the ceiling) for both
revisions. What a block isolates and why its ceiling is the right one:
[`benchmarks/common/conv_blocks/README.md`](../benchmarks/common/conv_blocks/README.md).

**4. Whole-kernel A/B (GPU, minutes).** Parts do not add up, so confirm on
the real kernel:

```bash
python -m benchmarks.common.conv_blocks ab --instance "$INSTANCE" --base "$BASE" -o ~/rocke-runs/ab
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
python tests/conv_coverage.py evidence --records "$RUN"     # RUN: the run folder conv_check.py printed first
python tests/conv_coverage.py check                         # the ratchet test_conv_coverage.py runs
python tests/conv_coverage.py check --base origin/<target>  # also fails if a hole or the floor exceeds the base's
```

`report` prints a two-line legend of its cells under the table; `check`
prints one line saying what it checked, or each problem with its fix.
`evidence` reads a `conv_check.py` run folder (or any `ROCKE_RUN_RECORDS_DIR`)
and folds what the run actually built and launched into the map: per catalog,
the instances launched individually, and every place where a run disagrees
with the declarations (a file that declares numeric evidence on this arch
but launched nothing, or launched a family it does not declare).

## 5. Adding a conv test

1. **Tier and entry.** A new test goes to the standard tier only when it is
   a cheap host unit test (well under a second in all); anything else goes
   to the comprehensive tier, because the standard tier's time budget is
   spent. The rules: [`TESTING.md` §5.0.3](../../TESTING.md#503-choosing-a-tier-and-an-entry-for-a-test).
   A file in `library/tests/` is run only by the entry that names it in
   `tests/ctest_lists.cmake`. For a cheap host unit test that is one line in
   the list of the host conv entry, `rocke_library_conv_pytest`:

   ```cmake
   set(_ROCKE_LIBRARY_CONV_TESTS
       ...
       "test_conv_my_new_check.py"
   ```

   Anything else goes into a comprehensive entry, here one of its own:

   ```cmake
   rocke_library_pytest_entry(rocke_library_conv_my_new_check_pytest
     TESTS test_conv_my_new_check.py
     ARGUMENTS -v -rs
     LABELS ckc python conv host comprehensive full
     TIMEOUT ${ROCKE_TEST_TIMEOUT_SCHEDULED})
   ```

   (`GPU` after the entry name and the label `gpu` instead of `host` for a
   test that needs a GPU), and a file only a comprehensive entry runs needs
   a record in `platform/python/rocke/tests/pending_lanes.py`, beside the
   other conv records there:

   ```python
   _SCHEDULED_TIERS.waiting(
       "library/tests/test_conv_my_new_check.py",
       "it builds every conv catalog instance: it runs only in "
       "rocke_library_conv_my_new_check_pytest, a comprehensive-tier entry",
       _LIBRARY,
       whole_file=True,
   ),
   ```

   A conv test file that no entry selects and no record names is listed by
   `conv_check.py` (in the plan, also with `--list`, and in the
   attestation: "selected by no entry"), and the run is GREEN with warnings
   until it is registered.
2. **Skips.** A case the machine cannot run skips through
   `rocke.tests.lanes` (`skip_needing_arch`, `skip_until`), so the runner
   can class it; a bare `pytest.skip` reads as unexpected.
3. **Coverage.** Add one line to `tests/conv_coverage_declarations.py` saying
   what the file covers (level, directions, families, arches, oracle), then
   run `python tests/conv_coverage.py check`.
4. **Forecast.** A test that joins a standard entry grows its test count;
   before pushing, build and install the provider (section 1) and run
   `python ../tools/ci_forecast.py --install <install>`, or `gate` with
   `--forecast --install <install>`. An entry that
   outgrew its recorded count is fixed with `--fix scale` (an estimate) or
   `--fix local-run`; the bookkeeping goes in its own last commit.
5. **Run `gate`** (with `--changed` while iterating) and paste the
   attestation.

## 6. When CI's compiler changes

CI compiles kernels with the COMGR of the TheRock revision the branch pins
(`therock-ref` in `.github/actions/ci-env/action.yml`). When that pin moves,
`python tools/setup_dev_env.py` builds a new environment for it, and
`conv_check.py` then reports the loaded compiler as one the health budgets are
not blessed for. Two records follow the compiler, each refreshed with one
command under the new environment, from `rocke/library`:

```bash
python -m benchmarks.common.conv_health bless --reason "<why these instances may spill under this build>"
python -m benchmarks.common.conv_health alloc-check --validate --record --reason "<what was validated>"
```

`bless` prints every allowance it adds, raises, lowers or drops for the new
build; read them, because an instance that newly spills or loses occupancy
under the new compiler is a finding for its owner, not bookkeeping
(`conv_health diff OLD.json NEW.json` on two `collect` reports, one per
compiler, names them). `alloc-check --validate` plants faults into the new
compiler's own dumps and records the build only when every one is reported.
Then run `gate`: the per-instance numeric check must pass for the local arch
under the new compiler, and the allocation check covers the arches this
machine cannot launch. Commit the two data files with the change that needs
them, or on their own. Both are required: where the budgets cover the loaded
build and the validation list does not, the allocation tests fail (they skip
only on a build neither file knows). `--reason` becomes the recorded evidence
text, so write the whole claim, or append to the text already there.
