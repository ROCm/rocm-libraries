# Runners and Install Layout

Runners execute lane builds and tests on target hardware or isolated host environments under the CLI contract in [report.md](../report.md). See [SKILL.md](../SKILL.md) for entry options and [RUNBOOK.md](../RUNBOOK.md) for cycle orchestration.

## Quick start with `local-gpu-runner.sh`

The built-in [local-gpu-runner.sh](local-gpu-runner.sh) runs lanes on a local GPU workstation (or `host` when `--arch host` is passed), pinning `ROCR_VISIBLE_DEVICES` and serializing GPU execution per device with `flock`.

1. **Pre-built install (`--install <prefix>`):** Reuse the Step 4.1 default install or any compatible prefix `<prefix>` when the orchestrator host and local runner share OS, ROCm, and Python. `--install` trusts the caller's `<head>` without rebuilding:

   ```text
   runners:<runner> projects/hipdnn/tools/ai/skills/hipdnn-exploratory-testing/runners/local-gpu-runner.sh --name <runner> --state-dir <state-dir> --device 0 --install <prefix>
   ```

2. **Multi-GPU workstation:** Register one runner per GPU sharing `<state-dir>` so locks and job records stay organized by `--name`:

   ```text
   runners:gpu0 projects/hipdnn/tools/ai/skills/hipdnn-exploratory-testing/runners/local-gpu-runner.sh --name gpu0 --state-dir <state-dir> --device 0 --install <prefix>
   runners:gpu1 projects/hipdnn/tools/ai/skills/hipdnn-exploratory-testing/runners/local-gpu-runner.sh --name gpu1 --state-dir <state-dir> --device 1 --install <prefix>
   ```

3. **Isolated exact-`<head>` builds (`--prepare-cmd <exe>`):** When `--install` is omitted, pass `--prepare-cmd <exe>` pointing to an executable invoked as `<exe> <head> <variant> <clean-prefix>` that checks out exact `<head>` and installs into `<clean-prefix>`. `local-gpu-runner.sh` builds in a temporary prefix and atomically promotes it so partial builds are never exposed.

## Writing a custom or cluster runner

Use [local-gpu-runner.sh](local-gpu-runner.sh) as the reference implementation. A custom runner must satisfy these key invariants:

- **Exclusive GPU per slot:** Concurrent jobs must not share a GPU unless `describe` explicitly declares `gpu-sharing: shared`. `jobs-at-once` in `limits` must reflect true concurrent capacity.
- **Prompt `async` `submit`:** Return `<job>` immediately (possibly `queued`) without waiting for hardware; `xt_runner.py` holds `.lock-runner-<runner>` across `submit`. Exit non-zero with a clear message if a request can never be satisfied.
- **Per-job `status`:** Report `queued`, `running`, `done`, or `failed` for that job only, not for an enclosing allocation. `done` means `fetch` can write a valid `outcomes.tsv`.
- **Strict `fetch`:** Exit non-zero and write nothing if the job is not yet `done` or `failed`. Exit `0` for both `done` and `failed` once a valid 7-column `outcomes.tsv` and logs are written.
- **Runner-scoped `list`:** Print only job IDs submitted to this runner for `XT_RUN_ID`, even when multiple runners share `<state-dir>`.
- **First-colon filter splitting & fresh `<out-dir>`:** Split `<lane-dir>[:<filter>]` on the first `:` only; reject `<out-dir>` if it overlaps `<lane-dir>` or already contains `outcomes.tsv` or `lanes/`.
- **Build-failure synthesis:** When a lane build fails, synthesize `<lane>/build ERROR` in `outcomes.tsv` with the build log rather than silently dropping the lane.

Qualify a new or modified runner once against a run's `lanes/SMOKE` using `xt_runner.py`:

```bash
xt_runner.py check <run-dir> <runner> --install-id <id> [--concurrency]
```

Where `<run-dir>` is the initialized run directory, `<runner>` is the registered runner name, `<id>` is a prepared install ID, and `--concurrency` verifies that `jobs-at-once` concurrent `SMOKE` jobs land on distinct GPUs (unless `gpu-sharing: shared`).

## Install layout and superbuild delta

Use [hipdnn-superbuild](../../hipdnn-superbuild/SKILL.md) for base presets (`hipdnn-providers-all`) and ingestor, SDPA, rocKE, kpack, and `ENABLE_CLANG_TIDY` flags, and consult `ROCm/TheRock` (`FLAGS.cmake`, `ml-libs/CMakeLists.txt`) for release-parity feature flags. Only the exploratory-testing delta is listed here:

- **Clean install prefix and `lib/` layout:** Presets inherit `/opt/rocm`, and RPM distributions default `GNUInstallDirs` to `lib64/`, whereas `HarnessCommon.cmake` and `run-tests.sh` expect `lib/`. Configure with an explicit clean prefix `<clean-prefix>`, build into `<build-dir>`, and install:

  ```bash
  cmake --preset hipdnn-providers-all -B <build-dir> \
    -DCMAKE_INSTALL_PREFIX=<clean-prefix> -DCMAKE_INSTALL_LIBDIR=lib \
    -DROCM_LIBS_ENABLE_COMPONENTS="hipdnn;miopen-provider;hipblaslt-provider;hip-kernel-provider;hipdnn-python" \
    -DHIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON \
    -DHIPDNN_SKIP_TESTS=ON -DMIOPENPROVIDER_SKIP_TESTS=ON -DHIPKERNELPROVIDER_ENABLE_TESTS=OFF
  cmake --build <build-dir> --parallel <cores>
  cmake --install <build-dir>
  ```

  `<cores>` is the host build CPU budget. Add `HIPKERNELPROVIDER_ENABLE_FLYDSL` and `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` as needed; when DVC-backed descriptors (`FlyDSL` and/or `rocKE`) are enabled, run `dvc pull -r ingestor` before configuring.
- **Python staging and required install layout:** Building `hipdnn-python` requires Python 3.12+ (`Development.Module`). Because `frontend_bindings` has no CMake `install()` rule, stage `hipdnn_frontend` and the built `hipdnn_frontend_python*.so` into `<install>/python/hipdnn_frontend/` (see `projects/hipdnn/python/README.md` and `projects/hipdnn/python/frontend_wheel_package/pack_frontend_wheel.py`), where `<install>` is the install prefix, and ensure `numpy` and `pytest` are available in `HARNESS_PYTHON`. A valid install contains:
  - `lib/`
  - `lib/cmake/hipdnn_frontend/`
  - `lib/cmake/hipdnn_test_sdk/`
  - `lib/hipdnn_plugins/engines/`
  - `python/hipdnn_frontend/`
- **Optional runner-side sparse-checkout cone:** Source-building `prepare` hooks may use a sparse checkout covering `cmake`, `shared/ctest`, `projects/hipdnn`, `dnn-providers`, and `.dvc` (cross-reference `projects/hipdnn/docs/Building.md`). Keep the orchestrator's `repo:` checkout full-history, non-shallow, and non-partial.
- **SMOKE bar:** Every `prepare` install must pass `lanes/SMOKE` and load the target architecture's providers in `SMOKE_ENGINES`.
