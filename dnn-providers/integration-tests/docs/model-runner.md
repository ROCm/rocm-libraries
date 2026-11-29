# Model runner

`hipdnn_model_runner_tests` makes test cases from an operation model at run time. It does not
read bundle files. It generates one case, runs it, records it, and discards it. Then it goes to
the next case.

Build it with `-D HIPDNN_IT_ENABLE_MODEL_RUNNER=ON`.

## Files

Each operation has a folder `models/<op>/`. The build copies it to
`lib/integration-test-bundles/models/<op>/`. The runner reads the copy next to its own binary,
so an edit to an installed file takes effect without a rebuild.

| File | Contents |
|---|---|
| `model.yaml` | Settings, their values, a usage label per value, rules, named bases, tensor shapes, tier counts |
| `graph.template.json` | The graph, with `${case....}` placeholders that the runner fills |
| `fingerprint.txt` | The hash of `model.yaml` and the generator version. The runner stops when it does not match |
| `ledger.support.json` | Per engine and GPU: the case keys that the engine accepted and got right |
| `pins.yaml` | Optional. Hand-written cases that a tier always runs |

## Running

```
hipdnn_model_runner_tests --op sdpa_fwd --tier quick --generator plan \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML> \
    --report-dir <dir>
```

- `--tier quick|standard|comprehensive|full` runs the cases of that tier. Each tier holds the
  cases of the tiers below it. `--increment` runs only the cases that the tier below does not hold.
- `--generator plan|poc|random` selects the case generator.
- `--list` prints the cases and runs nothing. `--list-file <path>` writes them to a file.
- `--start S --count N` runs N positions from position S.
- `--engine GPU_REF` runs the GPU reference as the engine under test.
- `--oracle gpu|cpu` selects the reference that gives the expected values. The default is gpu.
  With cpu, a case with more tensor elements than `--cpu-oracle-max-elements` is not checked.
- `--data-seed N` changes the input data. The default is 0.
- `--no-validate` does not call `validate()` after `from_binary()`.
- `GTEST_TOTAL_SHARDS` and `GTEST_SHARD_INDEX` split a run. Shard k runs the positions i with
  i mod N = k.

The runner prints one `MR` line per case and a summary at the end. With `--report-dir` it also
writes `records.jsonl` (one JSON object per case) and `ledger-delta.json`. The exit code is not
zero when a case fails.

## Verdicts

| Case | Engine accepts | Engine declines |
|---|---|---|
| The graph does not build | FAIL | FAIL |
| The oracle supports it | PASS or FAIL from the comparison | PASS. FAIL when the ledger lists the key, or a pin names the engine |
| The oracle does not support it | FAIL, or SKIPPED by a `cause = "reference"` skip | PASS |
| Too large for `--oracle cpu` | NOT_CHECKED_SIZE | PASS |
| A `[[defect_skips]]` entry matches | SKIPPED | SKIPPED |

The runner checks the skips first. A skipped case does not run. Each record names the cell in
its `cause` field, for example `accepted`, `declined` or `mismatch`. The summary counts the
verdicts (`MR-SUMMARY`) and the causes (`MR-CAUSE`).

## Engine TOML

The runner reads the engine TOML that `--test-config` names. Tolerances come from
`[[tolerance_overrides]]` and `[[validator_overrides]]`. Their `filters` match the case name,
for example `SdpaFwd.bf16_*`. Two sections are for the runner only:

```toml
[model_runner.sdpa_fwd]
base = "bshd"                # a base of the model; without it the run uses the plain base

[[defect_skips]]
ticket = "ALMIOPEN-1234"
op = "sdpa_fwd"              # optional; without it the entry applies to every operation
cause = "engine"             # or "reference"
reason = "wrong output for head size 192"
archs = ["gfx942"]           # optional
platforms = ["linux"]        # optional
when = { head_dim_qk = "d192", dtype_q = ["bf16", "fp16"], bias = "!= absent" }
```

A `when` value is a value id of the model, `"= <id>"`, `"!= <id>"`, or a list of ids. Every
term must match. The first matching entry wins. The runner does not read `[[test_skips]]`; those entries apply to
the bundle tests only.

## Ledger

After a run, merge the delta into the ledger by hand:

```
python3 scripts/model_runner/ledger.py apply <report dir>/ledger-delta.json
```

The delta lists the new keys that the engine accepted and got right, and the ledger keys that
the engine now declines. Commit the changed `ledger.support.json` when you agree with it.

## CTest

`cmake/ModelRunnerTests.cmake` defines `hipdnn_add_model_runner_test()`. Each call adds one
tier increment. The labels are the tier labels, `model_runner`, the operation and the engine.

## SDPA forward

The model is `models/sdpa-fwd/`. It has 50 settings, for example the data types, head sizes,
dimension orders, masks, bias, dropout, paged K and V, and ragged batches. `ops/sdpa_fwd/Hooks.cpp`
gives the values of the index tensors (sequence lengths, ragged offsets, page tables) and the
floating-point attributes.

The model has one named base: `bshd` (the packed BSHD layout of every operand).
`hipkernel_Gfx942AttentionDense.toml` names `bshd`, because that engine declines other layouts.

CTests:

| Test | Engine | Tiers |
|---|---|---|
| `hipdnn_model_runner_sdpa_fwd_GPU_REF_<tier>` | the GPU reference, against the CPU reference | quick, standard |
| `hipdnn_model_runner_sdpa_fwd_ASM_SDPA_ENGINE_<tier>` | `ASM_SDPA_ENGINE` | all four |
| `hipdnn_model_runner_sdpa_fwd_hipkernel_Gfx942AttentionDense_<tier>` | `hipkernel:Gfx942AttentionDense` | all four |

The engine tests need `HIPDNN_ENABLE_SDPA=ON`. `ASM_SDPA_ENGINE` also needs the target
`asm_kernel_kpack`. `hipkernel:Gfx942AttentionDense` needs `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`,
`HIPKERNELPROVIDER_ENABLE_ROCKE=ON` and its DVC files.

After you edit `model.yaml`, write the new fingerprint to `fingerprint.txt`. The runner prints
the expected value when they do not match.

## Pointwise

The model is `models/pointwise/`. It has one `PointwiseAttributes` node. Its settings are the
mode, the mode parameters, the data types of the inputs, the output and the computation, the
rank, the layout, and the broadcast of one input. The mode decides the number of inputs. The
model holds only the modes and data types that both references support. The pointwise pack
has no C++ code.

Two model features serve this pack:

- A tensor's `dims` can be one list per value of an axis, for example
  `{by: rank, values: {r3: [N, C, W], r4: [N, C, H, W]}}`.
- `fills` gives an input fill recipe per tensor and per value of an axis. A recipe is the JSON
  of a bundle case's `inputs` entry. For example, `log` and `sqrt` read inputs from 0.25 to 2.
  A case without a recipe gets the default fill.

CTests:

| Test | Engine | Tiers |
|---|---|---|
| `hipdnn_model_runner_pointwise_GPU_REF_<tier>` | the GPU reference, against the CPU reference | quick, standard |
| `hipdnn_model_runner_pointwise_hipkernel_StandalonePointwise_<tier>` | `hipkernel:StandalonePointwise` | all four |
| `hipdnn_model_runner_pointwise_MIOPEN_ENGINE_<tier>` | `MIOPEN_ENGINE` | all four |

`hipkernel:StandalonePointwise` needs `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`. `MIOPEN_ENGINE` needs
the `miopen-provider` component.
