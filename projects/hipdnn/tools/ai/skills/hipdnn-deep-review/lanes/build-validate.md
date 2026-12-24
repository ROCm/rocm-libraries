# Lane: build and validate (`RUN`)

Build what the change touches at `$HEAD` and run the tests that exercise it, following the PR's own instructions where it gives
them. Provider builds and tests use [hipdnn-superbuild](../../hipdnn-superbuild/SKILL.md) and
[hipdnn-superbuild-test](../../hipdnn-superbuild-test/SKILL.md). Work in `$SCRATCH/RUN/`.

## Steps

1. **Checkout.** Create a full (non-sparse) checkout without writing to `$CLONE`. `fullclone` (from `env.sh`) shares `$CLONE`'s
   objects and fetches the blobs `$CLONE` lacks from the real origin; it reuses an existing directory and moves it to the SHA:

   ```bash
   . ./env.sh; mkdir -p "$SCRATCH/RUN"; fullclone "$SCRATCH/RUN/head" "$HEAD"
   ```

   Tests resolve paths against the repository root, so `$SCRATCH/RUN/head` is a full checkout. Create `$SCRATCH/RUN/base` the same
   way (`fullclone "$SCRATCH/RUN/base" "$BASE"`) only for a base reproduction (steps 6 and 7). A change that builds nothing (docs or tooling only) still needs `$SCRATCH/RUN/head` for
   `pre-commit` (a sparse clone is fine there); other read-only checks may run in `$REPO`, but `pre-commit` never does. Never
   build in `$REPO` or `$REPO_BASE`. Without a ROCm install, CMake, Ninja and a C++ toolchain, build nothing and write
   `Build: none (<missing>)` under **Coverage**; `defect` and `test-gap` candidates then stay `UNVERIFIED`.
2. **Select tests.** Only those that reach the changed files. Record each changed file's selected tests.
3. **Route by what changed.** Use the PR's stated steps if it gives them; otherwise:

   | Changed | Build | Tests | Select |
   |---|---|---|---|
   | Core C++ or CMake, `projects/hipdnn/**` | hipdnn-superbuild (the same path on Linux and Windows) | hipdnn-superbuild-test, component `hipdnn` | Its `--filter` input; `ctest -R <regex>` or `-L <label>` where the component's tree registers CTest |
   | Provider or integration tests, `dnn-providers/**` | hipdnn-superbuild | hipdnn-superbuild-test | Its component, scope and `--filter` inputs |
   | Python bindings or wheel, `projects/hipdnn/python/**` | Superbuild with the bindings, then the wheel (`projects/hipdnn/python/README.md` § "Testing the Wheel") | pytest on `projects/hipdnn/python/frontend_wheel_package/tests` | `-k <expr>` or node ids; `-m "not gpu"` on the host |
   | Other Python tooling with a `tests/` dir | None | That pytest suite (e.g. `projects/hipdnn/tools/DescriptorGenerator/tests`) | `-k`, node ids; markers from `pytest.ini`, `pyproject.toml` or `conftest.py` |
   | AI skills, `projects/hipdnn/tools/ai/**` | None | `python3 projects/hipdnn/tools/ai/validate-skills.py`; pytest on `projects/hipdnn/tools/ai/tests` | Whole suite |
   | Docs | Doxygen (`projects/hipdnn/Doxyfile`) for frontend API docs; Sphinx (`projects/hipdnn/docs/user-guides/conf.py`) for the user guide | Relative links and anchors in changed Markdown resolve | Changed files |
   | Core C++ or CMake with new options or install rules | Also configure only: tests OFF, in the superbuild and (Linux) the standalone `projects/hipdnn` build (`projects/hipdnn/docs/Building.md`, `projects/hipdnn/CMakePresets.json`) | The configure exits 0 | — |
   | ASAN | Host-only configure with `-DBUILD_ADDRESS_SANITIZER=ON`; device ASAN (Linux, `HSA_XNACK=1`) needs a GPU: an approval request (`projects/hipdnn/docs/testing/KNOWN_TESTING_GAPS.md`, § "Sanitizers and platforms") | Host-runnable tests that exercise the ownership paths in question | `ctest -R <regex>` |
   | `plugin_sdk`, `data_sdk`, `flatbuffers_sdk` or `test_sdk` | The consumer providers' host builds, hipdnn-superbuild | The consumer providers' host tests that **Consumers** (`CONTEXT.md`) lists, hipdnn-superbuild-test | Those tests |
   | Ingestor descriptors, `.dvc` pack pointers, `packs/` dispatch code, the packer or plugin SDK ingestor headers; any `IMPACT` `heuristic` row | The census build below | The host census of every touched arch, unfiltered (below) | `ctest -R` of the census regex below |
   | Anything | — | `pre-commit run --files <changed files>`, only in `$SCRATCH/RUN/head` (hooks include `verify-support-claims`, `check-yaml`) | Changed files |

   **Shipped heuristic models.** Such a change can move the selector revision a shipped model recorded, and no other test fails when
   it does. What the host census of an arch is, and what it checks, is in
   [../../hipdnn-ingestor-impact/reference.md](../../hipdnn-ingestor-impact/reference.md) *Shipped heuristics*. Touched arches are
   the arches of the `changed` `heuristic` rows plus the arches the change names. `RUN` starts in the first fan-out, before
   `IMPACT` returns, so get the rows yourself with the refs `IMPACT` uses
   ([runtime-impact.md](runtime-impact.md) step 1); `IMPACT`'s Handoffs census list is the cross-check, and a disagreement is
   reported:

   ```bash
   ( . ./env.sh; python3 "$SKILL/../hipdnn-ingestor-impact/scripts/impact.py" heuristics \
       --repo "$CLONE" --base "$BASE" --head "$HEAD" --target-tip "$TARGET_TIP" )
   ```

   Census entry names take concrete targets only. Run the census of every touched arch the way PR CI's `HipDNN Linux L1 Census`
   job (`hipdnn-linux-l1-census` in
   `.github/workflows/component-ci-hipdnn-superbuild.yml`) does, in `$SCRATCH/RUN/head`:

   1. Pull the production descriptors:

      ```bash
      dvc pull --recursive dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors
      ```

      With `-DHIPKERNELPROVIDER_ENABLE_ROCKE=ON`, configure also checks the rocKE integration descriptors, and
      `-DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` makes an unpulled one a `FATAL_ERROR`. Pull those too:

      ```bash
      dvc pull --recursive dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/test_descriptors/integration/rocKE
      ```

   2. Configure the superbuild with the job's flags. `<archs>` is the touched arches, `;`-separated. `<rocm>`, `<python>` and
      `<kpack>` are what the job's earlier steps set up. `<rocm>` is the ROCm SDK. `<python>` is the interpreter of a virtual
      environment with `.github/requirements-hipdnn-superbuild-ci.txt` installed and `rocm_kpack` installed into it from
      `shared/kpack` of `rocm-systems` at the `kpack-ref` of `.github/actions/ci-env`: the requirements file lacks `msgpack` and
      `zstandard`, which that install brings in. `<kpack>` is the directory that contains `rocm_kpack/` (its parent, not
      `rocm_kpack/` itself): the environment's `site-packages`, or `<rocm-systems>/shared/kpack/python` when `<python>` already
      has `msgpack` and `zstandard`. Configure fails with `FATAL_ERROR` when `<kpack>/rocm_kpack/kpack.py` does not exist
      (`dnn-providers/hip-kernel-provider/cmake/KpackPython.cmake`). Add `-DHIPKERNELPROVIDER_ENABLE_ROCKE=ON` when a row's
      engine is under `descriptors/rocKE/`, after the `dvc pull` of that engine's integration descriptors in step 1; the job
      leaves it off.

      ```bash
      cmake --preset hip-kernel-provider -GNinja \
        -DROCM_PATH="<rocm>" \
        -DCMAKE_PROGRAM_PATH="<rocm>/lib/llvm/bin" \
        -DGPU_TARGETS="<archs>" \
        -DROCM_LIBS_ENABLE_ROOT_CTEST=ON \
        -DENABLE_CLANG_FORMAT=OFF \
        -DENABLE_CLANG_TIDY=OFF \
        -DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON \
        -DHIPKERNELPROVIDER_ENABLE_FLYDSL=ON \
        -DHIPDNN_ENABLE_KERNEL_INGESTOR=ON \
        -DHIPDNN_ENABLE_SDPA=ON \
        -DHIPKERNELPROVIDER_KPACK_PYTHON_DIR="<kpack>" \
        -DPython_EXECUTABLE="<python>" \
        -DPython3_EXECUTABLE="<python>" \
        -DHIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES=ON \
        -DHIPKERNELPROVIDER_MIN_PACKAGING_PROBES=1
      ```

   3. Check the entries before the build. Configure registers census entries only for an arch whose product shard it wires, so a
      dropped arch would leave the run green without it. An arch with no entry voids its census:

      ```bash
      for arch in <arch> ...; do
        ctest --test-dir build -N --show-only=json-v1 \
            -R "^hip-kernel-provider-hkp-census-${arch}-TestShippedEnginePredictors\$" \
          | jq -e '.tests | length == 1' > /dev/null \
          || { echo "no TestShippedEnginePredictors census entry for $arch" >&2; exit 1; }
      done
      ```

      Record each arch's `ctest --test-dir build -N -R '^hip-kernel-provider-hkp-census-<arch>-'` listing: it is the entry set
      the run must cover.
   4. Build the census binary; it depends on `hkp_packaging_product`, so this also packs every shard:

      ```bash
      cmake --build build --target hip_kernel_provider_census_tests
      ```

   5. Run every entry of the touched arches, with `-V` so the log keeps the output of passing entries:

      ```bash
      ctest --test-dir build -V -R '^hip-kernel-provider-hkp-census-(<arch>|...)-' --no-tests=error
      ```

   6. A `[  NOTE    ]` line that names an engine this build did not pack is not a pass for that engine: the census checked nothing
      for it. Configure again with that engine's family enabled, or count the arch as not run.

   **PR CI coverage.** This is the only case where PR CI stands in for the census. The `HipDNN Linux L1 Census` job covers an arch
   only for FlyDSL engines, and only for the entries its log at `$HEAD` shows it ran. Read the job log, not the job name or its
   conclusion: the log shows which archs the job configured and which entries it ran, and the job runs fewer entries than an arch
   registers. A row whose engine is under `descriptors/rocKE/` is never covered. Run the entries of a covered arch that the log
   does not show, and record the job, the run and the entries it covered under **Checked, no finding**.

   File **at most one finding per arch**: a `process` finding at `IMPORTANT` for each touched arch whose census `RUN` neither ran
   green on every entry the arch registers nor credited from PR CI. **Where**: the arch and its `IMPACT` rows' model paths. A run
   `RUN` executes, or credits from PR CI, that is filtered to fewer entries than step 3 lists for the arch is incomplete. An
   author's census log is not credited here: its omitted entries are `AUTH`'s `test-gap`
   ([author-testing.md](author-testing.md) *Red flags*), and `RUN` lists them as `UNVERIFIED` as
   [../RUNBOOK.md](../RUNBOOK.md) *Borrowed evidence and dropped lanes* says.

   A raw standalone build is used only when the PR's own steps or the change itself requires it (options the superbuild does not expose), and never on Windows: it skips the superbuild's DLL staging (`amd_comgr.dll`, `amdhip64_<N>.dll`), so load failures would also occur at `$BASE`, be labelled pre-existing and drop coverage.

   Run `pre-commit` as `( . ./env.sh; cd "$SCRATCH/RUN/head" && PRE_COMMIT_HOME="$SCRATCH/RUN/pre-commit" pre-commit run --files
   <changed files> )`. Its hooks include fixers (black, `clang-format -i`, end-of-file-fixer, trailing-whitespace), which is why it
   never runs in `$REPO`. Then record `git -C "$SCRATCH/RUN/head" status --porcelain`: a hook that modified a file is a finding
   (the change is not clean); discard the modification.

   `<regex>`, `<label>`, `<pattern>` and `<expr>` come from step 2; `<changed files>` is the path list in `numstat.txt`. Enable
   every option the change depends on and say which; **Options and guards** (`CONTEXT.md`) lists them with their defaults.
   Write one `Flag: <NAME>=<value> (<configure line or preset>)` line under **Coverage** for each option enabled, for `AUTH`. Every scratch configure passes `-DENABLE_CLANG_TIDY=OFF` (the
   option of core and each provider, default ON off Windows, which makes CMake run clang-tidy on every translation unit) and,
   where the environment or a preset sets it, `-DCMAKE_CXX_CLANG_TIDY=`. Set a unique `TMPDIR` under `$SCRATCH/RUN/` for each
   attempt and clear it when a run is killed. Take `-j` and test parallelism from `Cores:` in dispatch-context.md (or `Overrides:`). Keep full logs in
   `$SCRATCH/RUN/`; read only tails and error lines.
4. **Registration.** Each new CTest test appears under its expected label: `ctest -N -L <label>`, or `ctest --show-only=json-v1`
   for every test's labels. Core registers through `add_hipdnn_test` (`projects/hipdnn/cmake/Tests.cmake`); providers through
   `add_unit_test_target`, `add_integration_test_target` (`dnn-providers/cmake/Tests.cmake`) and
   `add_external_integration_test_target` (`dnn-providers/integration-tests/cmake/HipdnnIntegrationTestHelpers.cmake`). Install
   with `cmake --install <build> --prefix $SCRATCH/RUN/prefix`; list installed core tests with
   `ctest --test-dir $SCRATCH/RUN/prefix/bin/hipdnn -N`.
5. **Run.** Run CPU-only selections locally. Run a GPU selection only when it is listed under `Approved:` in dispatch-context.md;
   put every other GPU selection under **Approval requests**. Whenever the PR description quotes a literal CLI smoke command and
   result (exit code, output size, or summary) that can run on the host or within `Approved:`, execute that exact command
   verbatim and record its exit code and output for `AUTH-f1` reconciliation.
   Loading a HIP or ROCm runtime library on the host to check which libraries it maps (dlopen,
   `/proc/self/maps`, `ldd`) is host work and needs no approval; device enumeration, kernel
   launches and GPU test selections do.
6. **Failures.** Rerun each failing selection once at `$HEAD` to separate flaky from broken, then at `$BASE` in
   `$SCRATCH/RUN/base`. A failure at both is pre-existing; attach both logs.
7. **Regression tests (M1).** For each regression test a defect fix adds, run it at `$BASE` (or at `$HEAD` with the fix reverted in
   a scratch copy of `$SCRATCH/RUN/head`) and record that it fails there and passes at `$HEAD`. Report the result under **Checked, no
   finding**, with no finding, so `TESTQ` and `AUTH` can settle M1.
8. **Account.** One row per suite under **Checked, no finding**: suite, arch, selected, passed, skipped, failed, engine, log; read
   counts and the serving engine from the logs. Record the build directory, install prefix, binaries, `compile_commands.json` path and the exact configure line so verifiers
   reuse them. A build tree is bound to its absolute path: do not relocate it, and mutate it only as [verify.md](verify.md) *Mutating a built tree* says.

## Findings

- PR steps that do not work as written (missing option, wrong target, missing dependency).
- Build warnings introduced by the change in files it touches.
- New tests not registered, not labeled, not installed, or skipped where they should run.
- Failures introduced at `$HEAD`, with the `$HEAD` and `$BASE` logs.
- Results that contradict the PR's testing claims.
- A touched arch whose census was neither run green on every entry it registers nor covered by PR CI: one `process` finding
  per arch (step 3, *Shipped heuristic models*).
