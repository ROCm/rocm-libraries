# Kintsugi documentation

Kintsugi is an MCP server that lets an agent plan, build, and evaluate hipBLASLt kernel
libraries. You can also edit kernel parameters from its command line.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="media/logo/kintsugi-logo-dark.svg"><img src="media/logo/kintsugi-logo.svg" alt="Kintsugi logo" width="200" height="200"></picture></p>

## Organization

Use the [generated reference](api-reference.md) to look up commands, options, MCP tools,
environment variables, and schemas, or run `hipblaslt-kintsugi --help` to list the commands. For
the wiki's organization and maintenance rules, see the Documentation section of
[`AGENTS.md`](../AGENTS.md).

## Introduction

| Page | Summary |
| --- | --- |
| [Overview](overview.md) | The overview describes what Kintsugi does and how its components work together. It also covers Kintsugi's limitations, command conventions, and exit codes. |
| [Getting started](getting-started.md) | The guide lists the requirements for each command and explains how to install Kintsugi or run it from a checkout. The first examples render the bundled report and plan edits for a shipped logic file, both without a GPU. |

## Using Kintsugi

| Page | Summary |
| --- | --- |
| [MCP server](mcp-server.md) | The MCP server gives an agent the advisor's tools, which rank hipBLASLt kernels, write logic files, and build Origami libraries. Depending on the mode, the advisor selects kernels with a performance model or a GPU measurement. |
| [Runtime edits](runtime-edits.md) | Kintsugi plans runtime edits from a logic file, times each queued edit against the unchanged kernel on a GPU, and exports the winning edits as a tuning overlay. Each stage has its own command, and `run` performs them all. |
| [Structural edits](structural-edits.md) | A structural edit changes a kernel parameter stored in a logic file, so it needs a rebuild. `structure` asks the generator which neighboring values are legal, and `patch` writes a legal edit as a diff or a patched logic file. |
| [Parameter space](parameter-space.md) | The `space` commands print the parameter space of a logic file or a tuning config and write an offline viewer. You can see which values TensileLite accepts for each kernel field, query the oracle about other values, and attach evidence. |
| [Optimization graph](optimization-graph.md) | For each edit in a report, the optimization graph shows why Kintsugi proposed it, whether a guard blocked it, and what was forecast and measured. `visualize` draws the graph as an offline page, and `graph` writes it as JSON. |

## Planner

| Page | Summary |
| --- | --- |
| [Planner overview](planner/overview.md) | The planner, `tensilelite.Kintsugi`, proposes edits to the kernels that a tuned hipBLASLt library selects, and TensileLite's generator checks each edit on the CPU. The overview introduces the planner's components, walks through a first run, and explains what its verdicts mean. |
| [Launch planner](planner/launch-planner.md) | For each exact-size row in a logic file, the launch planner proposes one override per runtime-tunable parameter. The guide explains how TensileLite's generator checks the overrides, what the plan records, and when the planner resolves an automatic `GlobalSplitU`. |
| [Structural planner](planner/structural-planner.md) | The structural planner replays changes to stored kernel parameters with the code that TensileLite runs during library creation. A plan records which neighboring values are legal and which fields a patch must write. |
| [Planner parameter space](planner/parameter-space.md) | A `kintsugi.space/1` document describes TensileLite's configuration space and the kernels placed in it. The guide explains how the format defines request states and the oracle's answers, how to attach evidence, and how to check parity against whole files. |
| [Adding a parameter](planner/adding-a-parameter.md) | Kintsugi can plan edits to a new TensileLite parameter once the parameter has an entry in the runtime-tunable table or the structural table. The procedure explains each field and how to check the result on a logic file. |

## Zero-shot libraries

A zero-shot build runs on the CPU and produces an Origami library for the target architecture
without GPU tuning. After the overview, the pages follow the order of a build.

### Method and scope

| Page | Summary |
| --- | --- |
| [Zero-shot overview](zero-shot/overview.md) | The overview follows a zero-shot build from the initial request through the acceptance check. It explains the constraints on a build and defines the terms used throughout the zero-shot pages. |
| [Components](zero-shot/components.md) | The guide groups the zero-shot modules by the part of the build that they serve and explains what each module does. |
| [Design decisions](zero-shot/design-decisions.md) | The guide explains the reasoning behind the zero-shot design. A table identifies which rules the build code enforces, which the MCP server enforces, and which are up to the operator. |
| [Limitations](zero-shot/limitations.md) | Kintsugi can publish a zero-shot library that fails its selection check, and a passing check does not establish that the generated code is correct. The guide explains which conclusions a build, its verdict, and the evaluation results support. |
| [Problem types](zero-shot/problem-types.md) | Kintsugi uses TensileLite's table to enumerate candidate GEMM problem types for the target architecture and assigns each type a verdict for every applicable layout. It classifies every other problem-type key as enumerated, fixed, excluded, or delegated. |
| [Request forms](zero-shot/request-forms.md) | A form is the set of fields that a request adds to its base problem type, such as a scale or a swizzled operand. Kintsugi probes each form and builds libraries for the forms that a job selects. |
| [MX cases](zero-shot/mx-cases.md) | An MX case is a class of requests with MX block scaling or a 4-bit or 6-bit input. Kintsugi evaluates each case in stages and builds a library for each supported case in scope. |
| [Coverage check](zero-shot/coverage-check.md) | The coverage check verifies that a job built a library for every problem type, layout, form, and MX case in its scope, and that each logic file's header matches the problem type of its library. |
| [Coverage cache](zero-shot/coverage-cache.md) | The coverage cache stores the results of the architecture enumeration on disk. For a job that spans several hosts, you can prepare the cache once so that every host reads the same rows without writing to it. |
| [Requests](zero-shot/requests.md) | The server selects the libraries of a zero-shot build from one request in plain English, structured fields, or both. It asks a question when it cannot use the request as stated, and each job records the effective request. |
| [Required settings](zero-shot/required-settings.md) | Required settings specify the kernel parameters and epilogue features that a zero-shot build must apply to every library. Kintsugi pins the parameters before the search, tries to attach the features after selection, and records any setting that it cannot apply. |

### Synthesis of one library

| Page | Summary |
| --- | --- |
| [Legality](zero-shot/legality.md) | To check whether a kernel exists, Kintsugi derives it with TensileLite and generates its assembly on the CPU. It also decides whether a library includes the default epilogue and whether it is built from MI or MAC kernels. |
| [Helper processes](zero-shot/helper-processes.md) | A library's worker can start helper processes to derive, assemble, and score kernels in parallel, without changing the result of a successful library build. Helpers use spare slots in the CPU budget and stop when you cancel the build. |
| [Kernel space](zero-shot/kernel-space.md) | The kernel space is the set of kernels that a zero-shot search can reach for one architecture, data type, and layout. Kintsugi classifies every TensileLite solution parameter as searched, pinned, or excluded and probes which values the target supports. |
| [Starting kernels](zero-shot/starting-kernels.md) | Kintsugi enumerates the starting kernels of a zero-shot search from TensileLite's parameter registry, and the search explores the legal kernel space by mutating parameter sets. Where the cost model is unreliable, Kintsugi adds a size predicate to some starting kernels. |
| [Shape sampling](zero-shot/shape-sampling.md) | Kintsugi selects and checks a zero-shot library on problem sizes that it samples from the library's size domain. After the freeze is verified, it draws a separate set of sizes for the GPU evaluation. |
| [Size-domain floor](zero-shot/size-domain-floor.md) | The hipBLASLt API accepts some problem sizes that no kernel derived for a library can serve, and the size-domain floor excludes those sizes from the library's domain. Kintsugi finds them by querying the generator and records the evidence. |
| [Scoring](zero-shot/scoring.md) | At each problem size, Kintsugi scores MAC kernels with the advisor's roofline and MI kernels with the Origami latency estimate that hipBLASLt uses for runtime ranking. Both scores use a device profile that Origami builds from a device record. |
| [Dispatch replay](zero-shot/dispatch-replay.md) | Kintsugi replays dispatch on the CPU to predict which kernel hipBLASLt launches for a given library and problem size. The replay applies the runtime's ranking, selection filter, and launch-grid limits. |
| [Selection](zero-shot/selection.md) | A zero-shot build uses MAP-Elites to shortlist legal kernels, then uses throughput loss to choose a set of kernels for each MI or MAC library. The library record reports loss statistics and, for MI libraries, bounds on mean efficiency and kernel count. |
| [Selection check](zero-shot/selection-check.md) | In each round, Kintsugi computes a library's throughput loss, finds the sizes with the highest loss, and feeds failing sizes back into the search. The selection check records the reasons for its verdict, but a failure does not block publication. |
| [Statistics](zero-shot/statistics.md) | The numbers in a zero-shot library record come from a performance model. The guide explains what each statistic means, why Kintsugi reports it, and what the record guarantees. |

### Building, publishing, and comparing jobs

| Page | Summary |
| --- | --- |
| [Publishing](zero-shot/publishing.md) | Each worker publishes its logic file only if TensileLite's logic check accepts a staged copy. After computing the job verdict and writing the job record, the driver tries to freeze the job so that later changes to the sealed files can be detected. |
| [Workers and the CPU budget](zero-shot/workers-and-budget.md) | A zero-shot build starts one worker process per library, and workers and helpers share a CPU budget. The guide covers CPU budget limits and explains how Kintsugi manages CPU slots when a worker dies or you cancel the build. |
| [Check processes](zero-shot/check-processes.md) | A command-line build can use check processes to serialize records for a merge and to parse logic files for the coverage check and the freeze. With check processes enabled, the build reads some files earlier. |
| [Stage records](zero-shot/stage-records.md) | A zero-shot build records the wall time, CPU time, peak memory, and process counts of every library stage and every job stage. |
| [Read guard](zero-shot/read-guard.md) | The read guard is a Python audit hook that logs file reads and blocks attempts to read existing logic files or built libraries during a zero-shot build. Kintsugi checks the `strace` output for native file reads that the hook misses. |
| [Shares](zero-shot/shares.md) | If a zero-shot job is too large or too slow for one host, hosts with matching fingerprints can each build one share without exchanging data. You can build an interrupted share again. |
| [Merging shares](zero-shot/merging-shares.md) | When Kintsugi merges shares into one job, it creates its own job plan, checks each share against it, and verifies every file before writing any output. The guide also covers the merged job record and what the checks cannot detect. |
| [Job identity](zero-shot/job-identity.md) | Two builds of the same request produce different bytes, so the identity command compares a normalized view of each frozen job and reports whether the two are the same build. |

### Evaluation on a GPU

| Page | Summary |
| --- | --- |
| [Evaluation](zero-shot/evaluation.md) | Kintsugi plans the GPU evaluation of a frozen job, but you run it outside Kintsugi. When you report the results, Kintsugi records them and runs an advisory acceptance check on the stored files. |
| [Evaluation methodology](zero-shot/evaluation-methodology.md) | By default, Kintsugi follows the documented parts of the product team's `hipblaslt-bench` timing procedure. For each default value, the guide explains the choice and cites the supporting evidence. |
| [Evaluation settings](evaluation-settings.md) | The guide lists the default value and status of each setting in Kintsugi's GPU timing methodology for zero-shot libraries. You can print the methodology, override individual settings, or replace the entire document. |
| [Run-time conditions](zero-shot/run-time-conditions.md) | For each frozen library, Kintsugi catalogs run-time conditions such as a nonzero beta, a bias, or padding. It adds timing cases for the conditions marked planned and verifies that each bench command issues the request specified in its timing case. |

### Server, runbooks, and case study

| Page | Summary |
| --- | --- |
| [Zero-shot MCP tools](zero-shot/mcp-tools.md) | In `--no-existing-logic` mode, the MCP server builds zero-shot libraries and rejects calls to tools that require the shipped logic tree. The other tools follow the stages of a build and its evaluation, and the server enforces that order. |
| [Build runbook](zero-shot/runbook.md) | In steps 0 to 5, you record the prerequisites, build the scorer, probe coverage, and run a traced build over MCP. The runbook also covers a build on several hosts. |
| [Evaluation runbook](zero-shot/runbook-evaluation.md) | After the server exits, you run steps 6 to 11 from the command line. You check the job's records, trace, and freeze, then plan the GPU evaluation, record its results, and run the acceptance check. |
| [gfx1201 case study](zero-shot/case-study-gfx1201.md) | The gfx1201 case study covers a CPU build of Origami libraries from one request and the GPU timings for the frozen libraries. It explains the cause of each finding and the resulting change to Kintsugi. |
| [gfx1201 case study, the build](zero-shot/case-study-gfx1201-build.md) | For the final gfx1201 build, the case study reports the contents and coverage of its 36 libraries, the selection-check statistics, the build cost, and the audit counts. It also covers later CPU runs with a wider search space. |
| [gfx1201 case study, the evaluation](zero-shot/case-study-gfx1201-evaluation.md) | The case study reports throughput ratios for two GPU evaluations of the frozen gfx1201 libraries. The first compares the frozen libraries with the shipped libraries at sampled sizes, while the second runs the product team's out-of-box test set against a newer develop tree. |

## Reference

| Page | Summary |
| --- | --- |
| [API reference](api-reference.md) | Sphinx generates the API reference from the code, and the guide shows the build command because the generated files are not checked in. Tests compare its lists of functions, commands, options, MCP tools, environment variables, and schemas with the code. |
| [Testing](testing.md) | Both test suites run on the CPU, directly with pytest or through a runner that groups tests by cost and checks coverage. Test markers identify a test's requirements beyond Python, and environment variables turn unexpected skips into failures. |
| [Design language](design-language.md) | The parameter-space viewer uses gold for results that the generator confirms and a red break for a refusal. When you change the viewer, keep its palette and marks, follow the layout rules, and meet the accessibility targets. |

## Talks

| Page | Summary |
| --- | --- |
| [Talks and presentations](talks.md) | Two short videos and the slides from the Kintsugi talk show how the MCP server runs a zero-shot build, and a table maps the terms they use to the terms in the docs. A short section explains which logo file to use on a light or a dark background. |

## Files outside the docs

For a quick start with the MCP server or the command line, see the
[Kintsugi README](../README.md). The
[planner README](../../../tensilelite/tensilelite/Kintsugi/README.md) introduces the planner
package. Agents working on Kintsugi follow the rules in [`AGENTS.md`](../AGENTS.md).

## Related pages

- [Overview](overview.md)
- [API reference](api-reference.md)
