# Triage

Every failure lands in one of three classes, and the class decides who acts:

| Class | Who acts | Typical evidence |
|---|---|---|
| **Device** | rerun the graph, or use another GPU of the device | GPU fault or hang with no kernel attributable; it does not repeat |
| **Engine** | the engine developer changes the branch | the same kernel id and knob tuple fails every time; compile errors; descriptors the loader refuses; nothing admitted |
| **Tools** | fix the command, or report the tool bug | argparse errors, Python tracebacks from `uhd_gen`, a reused output directory |

A fault attributable to one kernel id is **Engine** even when it looks like a GPU fault: rerun
that graph on another GPU of the device (`HIP_VISIBLE_DEVICES`); if the same kernel fails
there too, it is the kernel.

## Where the evidence is

- `hipdnn_corpus_gen`: stderr (per operation: engine queries, problems, constraint
  admissions, regimes short) and `<set>/<operation>/manifest.json` `reports`.
- A collection or training run (`uhd_gen generate`): `generation_manifest.json`
  (`failed_graphs`, `commands` with each call's argv, return code and descriptor
  environment) and the per-graph bench logs beside it.
- Validation: the rows document (`validate_l1.py` / `validate_l2.py`) and `decide.py`'s
  report, which names every failing gate's problems.
- The runtime: `HIPDNN_LOG_LEVEL=info` on a single `hipdnn_bench --graph <file>` call
  reproduces any one graph; on `hipdnn_corpus_gen --count 1` it shows why the engine refuses
  the problems it is offered.

## The engine's evidence (stop; the branch must change)

| Evidence | What the developer changes |
|---|---|
| a compile error in the build | fix it on the branch |
| engine missing from `hipdnn_list_engines`, or `is not registered by any loaded plugin` | the UED `name` is wrong, the UED failed a UED-level check (the plugin-load ERROR names it: an `operations` or `operations_match` value, the UED version, a name or id collision), or its descriptors are not built and staged for this arch (see [onboarding.md](onboarding.md)) |
| engine listed, but the log (`HIPDNN_LOG_LEVEL=info`) holds `engine '<engine>' declined at completion: <cause>` | a listing proves only that the UED parsed: the provider reads the engine's other descriptors at its first graph or by-id call, and this one failed to load them (the cause names the KMD, the packs or the symbol). The engine then declines every graph until the plugin is loaded again. Fix the descriptor or native pack on the branch; `hipdnn_validate_descriptors <per-arch root> --expect-engine <engine>` loads every descriptor up front and prints `VIOLATION: expected engine not found` for it |
| `VIOLATION:` from `hipdnn_validate_descriptors <per-arch root> --expect-engine <engine>`; the loader's `the model is not used and kernels rank by priority, then id` or `the model is not used -- ranking degrades to static_order` | fix the UED/KMD/UMD (undeclared knob, dangling uuid, bad arch key, duplicate tuple), then retrain |
| corpus_gen `Generated 0 problems` / exit 2 | the engine declined at completion (search the log for `declined at completion`), it does not run on this arch, the wrong operation or `--keep` facets, the UED `operations` tag omits the operation, or its graph matcher or UMDs admit nothing on this arch; rerun one operation with `HIPDNN_LOG_LEVEL=info --count 1` into a scratch directory and quote the engine's refusal (its plan builder's log line) |
| `deterministic catalog: all N problem(s)…` | every problem has one candidate: nothing for an L2 to rank; train the L1 |
| `the benchmark produced no successful valid timings` | every kernel failed to build or run, or was numerically invalid |
| rows with `numerically_valid: false`; promote refuses an invalid marker | fix the kernel or narrow the UMD; retraining cannot fix it |
| `timing response must carry a numerical-validation verdict` | the engine's bench path performs no correctness check |
| `the sweep did not time exactly the catalog it reported` | enumeration and sweep disagree for this engine |
| the same kernel id + knob tuple fails on two GPUs | fix or withdraw that kernel |
| a model ranks on a `$kernel.*` axis missing from the UED `knobs` or the KMD fields | declare the knob; the loader otherwise drops the model silently |

## The device's evidence (retry)

| Evidence | Action |
|---|---|
| `Memory access fault by GPU node`, `HSA_STATUS_ERROR_*`, `hipErrorLaunchFailure` / `hipErrorIllegalAddress`, a GPU reset, with no kernel attributable | rerun the graph; if it follows the GPU, use another |
| a `hipdnn_bench` call that never returns | the validation scripts record it (`timed_out`) and continue; rerun that graph alone on another GPU |
| out-of-memory kill | close other GPU work, or shard the collection |
| `Could not query device string: Stream device query failed`, `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, `rocminfo` lists no gfx agent; corpus_gen exits 2 with no engine refusal | the GPU is not visible to the process: in a container, pass `/dev/kfd`, `/dev/dri` and the `video` and `render` groups ([data.md](data.md)) |

## The tools' evidence (fix the command)

| Evidence | Fix |
|---|---|
| `: error: argument …`, `unrecognized arguments`, `the following arguments are required` | the command does not match this checkout's `uhd_gen`; check `--help` |
| `--output-dir must not exist; generation never overwrites a previous run` | write each run to a new directory |
| `generate requires a true problem holdout: 0 < --eval-fraction < 1` | pass a fraction in range, `--eval-benchmarks`, or `--recall` for a closed shape set |
| corpus_gen refuses a pack-coverage engine | pass `--kdp-root` |
| corpus_gen `focus <regime>: ... stopped at its share of --focus-queries`, or `SHORT of regime quotas` naming `--focus-queries` | the engine serves the regime too rarely for the focused search to fill it within the query limit; accept the shortfall (a floor tolerates it), raise `--focus-queries`, or lower the quota |
| every graph fails collection, the engine's load error naming a kernel file or archive under `<plugin dir>/arch_content/` | the build staged no kernels for this arch ([data.md](data.md), "Kernel files") |
| a Python traceback from `uhd_gen` | a tool bug; report it with the command and the checkout's SHA |

## Harmless noise

`Plugin path 'hipdnn_plugins/heuristics/' is invalid` means no heuristic plugins are
installed, and needs no action. corpus_gen's `no declared archetype was admitted for ...;
that combination is exploration only` is not a failure either: no named workload of the
operation was admitted for that combination, which the search still explores. The
declaration's own constraints refuse the archetypes of some combinations with or without an
engine (a convolution's 1-D with a sliced or reordered layout, 3-D with asymmetric padding):
a warning an engine-free run of the same operation and seed prints for the same combination
is not an engine report. Report it when the engine is meant to serve those workloads and an
engine-free run admits them. At `HIPDNN_LOG_LEVEL=info`, corpus_gen's
`engine '<name>' ... is disabled by HIPDNN_DISABLE_ENGINES; skipping it` lines name engines it
was not asked about: it adds every loaded engine but the asked ones to that variable and
reloads the plugins, so they are expected though you set no such variable.

corpus_gen's `WARNING: archetype <name> was never admitted (N drawn): ...` is expected when
the reason it gives is `--max-bytes`: the archetype's graphs are past the byte limit at every
declared size (matmul's `gpt3_175b_projection`, `sdpa_bwd`'s `gpt3_175b_prefill` and
`shared_kv_head_dim_512`, and both SDPA declarations' `video_dit_full_attention` at the default
256 MiB). `sdpa_bwd`'s
`long_context` has one size under that limit (batch 1, 32 heads, 8 KV heads, 8192 tokens,
head_dim 64: about 161 MiB in fp16), which only some combinations hold, so whether it is
admitted depends on the combinations a run draws (`--seed`, `--keep`); its warning is expected
too. With `--keep`, the reasons `no explored combination it fits was given points` and
`every draw broke a declared constraint` are expected as well (the run says `--keep` may have
left them out): the kept combinations can exclude every one the archetype fits, as
`--keep q.value_head_dim=same` does the MLA archetypes. Report the warning when the reason is
the engine declining an archetype it is meant to serve.

Some SDPA archetypes anchor graphs no CDNA engine served in the 2026-11-24 OOTB run:
`alibi_causal_lm` (both directions, ALiBi), `paged_kv_decode` (`sdpa_fwd`, paged KV),
`sdpa_bwd`'s `padded_head_dim` (head dims off the multiples of 8), `swin_window_relative_bias`
(a dBias row pitch off 16 bytes), `mla_absorbed_decode` (head dim 576), `gpt_oss_sink_training`
(learned sinks and their gradient) and `sdpa_bwd`'s `shared_kv_head_dim_512` (past FlyDSL's
32-bit offsets at 128 heads and 16384 tokens). Their warnings mix two reasons, and only one is
the engine. Engine-backed smoke runs at the default 256 MiB `--max-bytes` (2026-12-04:
`sdpa_fwd` on gfx950 with `hipkernel:flydsl_sdpa_cdna`, `sdpa_bwd` on gfx942 with
`hipkernel:flydsl_sdpa_bwd_split`) kept up to 16 refused points of each, of which the engine
declined 12 of `paged_kv_decode` and of the backward `padded_head_dim`, 9 of
`swin_window_relative_bias` and 2 of `gpt_oss_sink_training`'s 10, while most of
`alibi_causal_lm` (14 forward, 11 backward), `mla_absorbed_decode` (12) and
`gpt_oss_sink_training` (8) and all of `shared_kv_head_dim_512` were over `--max-bytes` and never
reached the engine (none of `shared_kv_head_dim_512`'s backward points fits 256 MiB; 8 of its
16 fit 4 GiB). Without `--keep`, the warning's `declined by the engine or a --keep clause` count
is the coverage gap: report it against the engine. Its `over --max-bytes` count is the size
ceiling, as above; a run with a larger `--max-bytes` puts those points to the engine. The
forward `padded_head_dim` is not a gap of this kind: FlyDSL's CDNA engine serves those head dims
on padded copies, and the declines its warning counts come from the points' other facets (the
gfx950 run's example is an fp8, dropout, packed-QKV point). Keep the warning in the set's notes:
it is the only place a declined graph is named, since corpus_gen writes only the graphs the
engine admits.

Those runs predate `sink_dtype`: every sink and dSink graph then had a FLOAT sink, which
`hipkernel:flydsl_sdpa_bwd_split`, the one engine that writes dSink, declines beside a 16-bit Q
(and every engine declines dSink on an fp32 graph). `gpt_oss_sink_training` now pins a bf16 sink,
as gpt-oss keeps it, which only gfx950's sink twin serves; on gfx942, which has none, its declines
are still the engine's. A FLOAT-sink `dsink` graph declined by every engine is not a coverage
gap to report: no engine serves that convention.

## Silent failures: green runs with useless results

| Symptom | Likely cause |
|---|---|
| every engine declines every graph | a CMake reconfigure emptied `lib/hipdnn_plugins/engines/arch_content/`; rebuild the descriptor staging targets |
| fewer engines registered than expected | a build restricted to a target list skipped descriptor staging |
| every config `config_not_applicable` | one engine's folder handed in as the tree instead of the per-arch root that owns `kpack/` |
| validation passes but the model has no effect | a benchmark winner record outranks the model: run with an empty `HIPDNN_CACHE_DIR` |
| an opaque model installs but is never read | it was trained under an id other than the one the provider declares |
| a candidate dropped into `HIPDNN_DESCRIPTOR_RUNTIME_DIR` "validates" | the runtime keeps the build's document for an id the build defines; validate with `HIPDNN_DESCRIPTOR_DIR` on a copy ([validate.md](validate.md)) |
| the model loads but scores nothing (static order) | a dotless feature name, or a `$kernel.*` axis missing from the UED knobs / KMD fields |
| regret suspiciously low | a holdout leak: `eval_problem_keys` intersect `training_problem_keys` |
| the model splits on `device.*` | device identity used as a feature |
| generate trained on fewer rows than collected | the dataset holds several revisions or L2s; a run reads one |
| held-out score jumps between rounds | different slices, or a drawn `holdout` instead of fixed `eval_benchmarks`; compare on the same rows |
| a new set returns far fewer graphs than asked with exclusions | the corpus_gen in the build predates walking through excluded configurations; rebuild it |

## Report

Per failure: the step, the class, the evidence line quoted, the graph and kernel when there is
one, and the action taken or the change the engine developer has to make.
